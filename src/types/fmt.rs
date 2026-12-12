//! Surface syntax shared by compiler diagnostics and the live environment.
use crate::core::ir::*;
use std::collections::{BTreeMap, BTreeSet};

fn variable_name(n: usize) -> String {
    if n < 26 {
        ((b'a' + n as u8) as char).to_string()
    } else {
        format!("t{}", n - 25)
    }
}

pub(crate) fn format_type(ty: &CoreType, types: &BTreeMap<TypeId, CoreTypeDecl>) -> String {
    format_type_with_params(ty, types, &[])
}

pub(crate) fn format_type_with_params(
    ty: &CoreType,
    types: &BTreeMap<TypeId, CoreTypeDecl>,
    params: &[TyVarId],
) -> String {
    let names = params
        .iter()
        .enumerate()
        .map(|(n, id)| (*id, variable_name(n)))
        .collect();
    TypePrinter::new(types, names).format(ty)
}

/// Keep the same variable names across both sides of a diagnostic.
pub(crate) struct TypePrinter<'a> {
    types: &'a BTreeMap<TypeId, CoreTypeDecl>,
    names: BTreeMap<TyVarId, String>,
    reserved: BTreeSet<String>,
    next: usize,
    qualified: BTreeSet<TypeId>,
}

impl<'a> TypePrinter<'a> {
    pub(crate) fn new(
        types: &'a BTreeMap<TypeId, CoreTypeDecl>,
        names: BTreeMap<TyVarId, String>,
    ) -> Self {
        Self {
            types,
            reserved: names.values().cloned().collect(),
            names,
            next: 0,
            qualified: BTreeSet::new(),
        }
    }
    /// Inspect all types before rendering either side, so collisions qualify both.
    pub(crate) fn disambiguate(&mut self, types: &[&CoreType]) {
        let mut pending = types.to_vec();
        let mut by_name = BTreeMap::<&str, BTreeSet<TypeId>>::new();
        while let Some(ty) = pending.pop() {
            match ty {
                CoreType::Adt(id, args) => {
                    if let Some(decl) = self.types.get(id) {
                        by_name
                            .entry(decl.name.rsplit('.').next().unwrap_or(&decl.name))
                            .or_default()
                            .insert(*id);
                    }
                    pending.extend(args);
                }
                CoreType::Fun(a, b) => pending.extend([a.as_ref(), b.as_ref()]),
                CoreType::Vec(t)
                | CoreType::IntMap(t)
                | CoreType::Fiber(t)
                | CoreType::Chan(t)
                | CoreType::StrMap(t) => pending.push(t),
                CoreType::Var(_) | CoreType::Prim(_) => {}
            }
        }
        self.qualified = by_name
            .into_values()
            .filter(|ids| ids.len() > 1)
            .flatten()
            .collect();
    }
    pub(crate) fn format(&mut self, ty: &CoreType) -> String {
        let mut output = String::new();
        self.write(ty, 0, &mut output);
        output
    }

    fn write(&mut self, ty: &CoreType, outer: u8, output: &mut String) {
        let precedence = match ty {
            CoreType::Fun(..) => 0,
            CoreType::IntMap(_) | CoreType::Fiber(_) | CoreType::Chan(_) | CoreType::StrMap(_) => 1,
            CoreType::Adt(_, args) if !args.is_empty() => 1,
            _ => 2,
        };
        if precedence < outer {
            output.push('(');
        }
        match ty {
            CoreType::Var(id) => {
                let name = self.names.entry(*id).or_insert_with(|| loop {
                    let candidate = variable_name(self.next);
                    self.next += 1;
                    if !self.reserved.contains(&candidate) {
                        break candidate;
                    }
                });
                output.push_str(name);
            }
            CoreType::Prim(p) => output.push_str(p.name()),
            CoreType::Vec(t) => {
                output.push('[');
                self.write(t, 0, output);
                output.push(']');
            }
            CoreType::IntMap(t) | CoreType::Fiber(t) | CoreType::Chan(t) | CoreType::StrMap(t) => {
                output.push_str(if matches!(ty, CoreType::Fiber(_)) {
                    "Fiber "
                } else if matches!(ty, CoreType::Chan(_)) {
                    "Chan "
                } else if matches!(ty, CoreType::IntMap(_)) {
                    "IntMap "
                } else {
                    "StrMap "
                });
                self.write(t, 2, output);
            }
            CoreType::Adt(id, args) => {
                if let Some(decl) = self.types.get(id) {
                    output.push_str(if self.qualified.contains(id) {
                        &decl.name
                    } else {
                        decl.name.rsplit('.').next().unwrap_or(&decl.name)
                    });
                } else {
                    output.push_str(&format!("Type#{}", id.0));
                }
                for arg in args {
                    output.push(' ');
                    self.write(arg, 2, output);
                }
            }
            CoreType::Fun(a, b) => {
                self.write(a, 1, output);
                output.push_str(" -> ");
                self.write(b, 0, output);
            }
        }
        if precedence < outer {
            output.push(')');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_shared_across_types_and_respect_annotation_names() {
        let program = crate::resolve::resolve_source("(module sample)").unwrap();
        let types: BTreeMap<_, _> = program.types.into_iter().map(|d| (d.id, d)).collect();
        let option_id = types.values().find(|d| d.name == "Option").unwrap().id;
        let option = |t| CoreType::Adt(option_id, vec![t]);
        let names = BTreeMap::from([(TyVarId(1), "a".into())]);
        let mut printer = TypePrinter::new(&types, names);
        let free = CoreType::Var(TyVarId(5));
        let named = CoreType::Var(TyVarId(1));
        let arrow = CoreType::fun(free.clone(), named);
        assert_eq!(
            printer.format(&CoreType::fun(arrow.clone(), option(option(free)))),
            "(b -> a) -> Option (Option b)"
        );
        assert_eq!(
            printer.format(&CoreType::IntMap(Box::new(CoreType::StrMap(Box::new(
                CoreType::vec(arrow)
            ))))),
            "IntMap (StrMap [b -> a])"
        );
    }
}
