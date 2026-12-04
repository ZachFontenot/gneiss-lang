// Included inside kernel::ops so the wire-facing harness and the low-level
// verified-Core RPCs share the same verifier, generation guards and live heap.
fn diagnostic_node(code: &str, diagnostic: &Diagnostic) -> String {
    let string = wire::quote;
    let optional = |s: &Option<String>| s.as_deref().map_or_else(|| "nil".into(), string);
    let span = |s: crate::span::Span| format!("({} {} {})", s.file_id, s.start, s.end);
    format!(
        "(diagnostic {code} {} {} {} {} {} {})",
        span(diagnostic.span),
        string(&diagnostic.message),
        optional(&diagnostic.title),
        optional(&diagnostic.label),
        wire::list(diagnostic.notes.iter().map(|n| format!(
            "({} {})",
            span(n.span),
            string(&n.label)
        ))),
        optional(&diagnostic.hint)
    )
}

fn run_session_op(
    s: &mut LiveSession,
    op: &str,
    args: &[Sexp],
    eval_fuel: Option<u64>,
) -> Result<String> {
    match (op, args) {
        ("read-module-source", [path]) => {
            let path = std::path::Path::new(string(path)?);
            if path.extension().is_none_or(|x| x != "gneiss") {
                return Err(invalid("expected a Gneiss module path"));
            }
            Ok(
                std::fs::read_to_string(path)
                    .map_or_else(|_| "nil".into(), |src| wire::quote(&src)),
            )
        }
        ("root-details", []) => Ok(wire::list(s.roots.values().map(|root| {
            format!(
                "(root (name {}) (ty {}) (summary {}) (created-gen {}) (revision {}))",
                wire::quote(&root.name),
                wire::quote(&crate::live::format_type(&root.ty, &s.active_gen.types)),
                wire::quote(&s.preview(root.value).summary),
                root.created_gen.0,
                root.origin_revision
                    .map_or_else(|| "nil".into(), |r| wire::quote(&r.0.to_string()))
            )
        }))),
        ("inspect-user-root" | "inspect-user-gc", [key]) => {
            let result = if op == "inspect-user-root" {
                s.inspect_root(string(key)?)
            } else {
                s.inspect_gc_id(GcId(
                    u32::try_from(number(key)?)
                        .map_err(|_| ("unknown-gc-id", "gc-id exceeds u32".into()))?,
                ))
            };
            result.map(|v| wire::inspected(&v)).map_err(|e| match e {
                InspectError::UnknownRoot(name) => ("unknown-root", format!("unknown root {name}")),
                InspectError::UnknownGcId(id) => {
                    ("unknown-gc-id", format!("unknown gc-id {}", id.0))
                }
            })
        }
        ("eval-fragment", [gen, owner, source, core, inputs, bind]) => {
            guard(s, gen)?;
            let owner = string(owner)?;
            let expr = string(source)?;
            let bind = optional(bind)?;
            let ids = root_inputs(s, inputs)?;
            let core = optional(core)?;
            if core.is_none() && !s.frontend.is_seed() {
                return Err(invalid(
                    "eval requires verified Core from the selected frontend",
                ));
            }
            let old_fuel = s.vm.fuel;
            s.vm.fuel = eval_fuel;
            let evaluated = match core {
                None => {
                    // Explicit seed recovery keeps exactly the seed's diagnostics and spans.
                    match s.eval_checked(Some(owner), expr, bind, true) {
                        Err(error) => Ok(Err(("invalid-request", error))),
                        Ok(_) => Ok(s
                            .eval(Some(owner), expr, bind)
                            .map_err(|e| ("runtime-trap", e))),
                    }
                }
                Some(text) => eval_entry(s, text, &format!("{owner}.$eval"), &ids).map(|d| {
                    let at = d.span;
                    s.eval_definition(d, at, ids, Some(expr), bind, false)
                        .map_err(|e| ("runtime-trap", e))
                }),
            };
            s.vm.fuel = old_fuel;
            match evaluated? {
                Err((code, d)) => Ok(diagnostic_node(code, &d)),
                Ok(out) => {
                    let p = s.preview(out.value);
                    Ok(format!("((value {}) (kind {}) (ty {}) (gc-id {}) (stdout {}) (stderr {}) (gen {}) (revision {}))",
                        wire::quote(&p.summary), wire::kind(p.kind),
                        wire::quote(&crate::live::format_type(&out.ty, &s.active_gen.types)),
                        p.gc_id.map_or_else(|| "nil".into(), |id| id.0.to_string()),
                        wire::quote(&out.stdout), wire::quote(&out.stderr), out.gen.0,
                        wire::quote(&out.revision.0.to_string())))
                }
            }
        }
        _ => Err(invalid(format!(
            "unknown kernel operation or wrong arguments for {op}"
        ))),
    }
}

fn eval_replacement(
    staged: &mut LiveSession,
    text: &str,
    entry: &str,
    inputs: BTreeMap<DefId, LiveRoot>,
    name: &str,
    fuel: u64,
) -> Result<Option<Diagnostic>> {
    let def = eval_entry(staged, text, entry, &inputs)?;
    let span = def.span;
    let old_fuel = staged.vm.fuel.replace(fuel);
    let result = staged.eval_definition(def, span, inputs, None, Some(name), false);
    staged.vm.fuel = old_fuel;
    Ok(result.err())
}
