//! Ordered pattern-matrix specialization, coverage and flat Core decision trees.
use super::lower::substitute;
use crate::{
    core::ir::*,
    diag::{Diagnostic, Result},
    span::Span,
};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Debug)]
pub(crate) enum Pat {
    Wild,
    Bind(LocalId, CoreType),
    Lit(Literal),
    Ctor(CtorId, Vec<Pat>),
}
impl Pat {
    fn wild(&self) -> bool {
        matches!(self, Self::Wild | Self::Bind(..))
    }
}
#[derive(Clone)]
pub(crate) struct Row {
    pub pats: Vec<Pat>,
    pub body: CoreExpr,
    pub index: usize,
    pub aliases: Vec<(LocalId, CoreType, CoreExpr)>,
}
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Head {
    Ctor(CtorId),
    Lit(Literal),
}
pub(crate) struct Compiler<'a> {
    pub types: &'a BTreeMap<TypeId, CoreTypeDecl>,
    pub next: &'a mut u32,
    pub reached: BTreeSet<usize>,
    pub span: Span,
    pub result: CoreType,
}
impl Compiler<'_> {
    fn local(&mut self) -> LocalId {
        let id = LocalId(*self.next);
        *self.next += 1;
        id
    }
    fn fields(&self, id: CtorId, ty: &CoreType) -> Vec<CoreType> {
        let d = &self.types[&id.ty];
        let CoreType::Adt(_, args) = ty else {
            unreachable!()
        };
        let sub = d.params.iter().copied().zip(args.iter().cloned()).collect();
        d.ctors
            .iter()
            .find(|c| c.id == id)
            .unwrap()
            .fields
            .iter()
            .map(|t| substitute(t, &sub))
            .collect()
    }
    fn aliases(&self, row: Row) -> CoreExpr {
        row.aliases
            .into_iter()
            .rev()
            .fold(row.body, |body, (id, val_ty, rhs)| CoreExpr::Let {
                id,
                ty_params: vec![],
                val_ty,
                rhs: Box::new(rhs),
                body: Box::new(body),
                span: self.span,
            })
    }
    pub fn compile(&mut self, cols: Vec<(CoreExpr, CoreType)>, rows: Vec<Row>) -> Result<CoreExpr> {
        self.compile_matrix(cols, rows).map_err(|missing| {
            let mut examples = missing
                .iter()
                .take(4)
                .map(|columns| {
                    if columns.len() == 1 {
                        format!("`{}`", columns[0])
                    } else {
                        format!("`({})`", columns.join(" "))
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            if missing.len() > 4 {
                examples.push_str(", ...");
            }
            Diagnostic::new(
                self.span,
                format!("non-exhaustive patterns: missing {examples}"),
            )
            .with_title("NON-EXHAUSTIVE MATCH")
            .with_hint("Add a matching clause or a wildcard `_` fallback.")
        })
    }

    // A missing row describes the current columns. Undo each specialization
    // on the way up to reconstruct patterns in source argument order.
    fn compile_matrix(
        &mut self,
        cols: Vec<(CoreExpr, CoreType)>,
        rows: Vec<Row>,
    ) -> std::result::Result<CoreExpr, Vec<Vec<String>>> {
        if rows.is_empty() {
            return Err(vec![vec!["_".to_string(); cols.len()]]);
        }
        if rows[0].pats.iter().all(Pat::wild) {
            let mut row = rows[0].clone();
            self.reached.insert(row.index);
            for (p, (e, t)) in row.pats.iter().zip(&cols) {
                if let Pat::Bind(id, _) = p {
                    row.aliases.push((*id, t.clone(), e.clone()));
                }
            }
            return Ok(self.aliases(row));
        }
        let col = rows[0].pats.iter().position(|p| !p.wild()).unwrap();
        let (scrutinee, ty) = cols[col].clone();
        let (heads, complete): (Vec<Head>, bool) = match &ty {
            CoreType::Adt(id, _) => (
                self.types[id]
                    .ctors
                    .iter()
                    .map(|c| Head::Ctor(c.id))
                    .collect(),
                true,
            ),
            CoreType::Prim(PrimType::Bool) => (
                vec![
                    Head::Lit(Literal::Bool(false)),
                    Head::Lit(Literal::Bool(true)),
                ],
                true,
            ),
            CoreType::Prim(PrimType::Unit) => (vec![Head::Lit(Literal::Unit)], true),
            _ => (
                rows.iter()
                    .filter_map(|r| match &r.pats[col] {
                        Pat::Lit(l) => Some(Head::Lit(l.clone())),
                        _ => None,
                    })
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect(),
                false,
            ),
        };
        let mut arms = vec![];
        let mut missing = Vec::new();
        for head in heads {
            let fields = match head {
                Head::Ctor(id) => self.fields(id, &ty),
                _ => vec![],
            };
            let binders: Vec<_> = fields.iter().map(|t| (self.local(), t.clone())).collect();
            let mut newcols: Vec<_> = binders
                .iter()
                .map(|(id, t)| {
                    (
                        CoreExpr::Local {
                            id: *id,
                            ty_args: vec![],
                            span: self.span,
                        },
                        t.clone(),
                    )
                })
                .collect();
            newcols.extend(
                cols.iter()
                    .enumerate()
                    .filter(|(i, _)| *i != col)
                    .map(|(_, x)| x.clone()),
            );
            let mut selected = vec![];
            for row in &rows {
                let mut row = row.clone();
                let p = row.pats.remove(col);
                let mut leading = match (&head, &p) {
                    (Head::Ctor(id), Pat::Ctor(other, args)) if id == other => args.clone(),
                    (Head::Lit(l), Pat::Lit(other)) if l == other => vec![],
                    (_, p) if p.wild() => vec![Pat::Wild; fields.len()],
                    _ => continue,
                };
                if let Pat::Bind(id, t) = p {
                    row.aliases.push((id, t, scrutinee.clone()))
                }
                leading.extend(row.pats);
                row.pats = leading;
                selected.push(row)
            }
            let body = match self.compile_matrix(newcols, selected) {
                Ok(body) => body,
                Err(witnesses) => {
                    for mut witness in witnesses {
                        let args = witness.drain(..fields.len()).collect::<Vec<_>>();
                        let name = match &head {
                            Head::Ctor(id) => self.types[&id.ty]
                                .ctors
                                .iter()
                                .find(|ctor| ctor.id == *id)
                                .unwrap()
                                .name
                                .clone(),
                            Head::Lit(Literal::Bool(b)) => b.to_string(),
                            Head::Lit(Literal::Unit) => "()".into(),
                            Head::Lit(Literal::Int(n)) => n.to_string(),
                            Head::Lit(Literal::String(s)) => format!("{s:?}"),
                            Head::Lit(Literal::Char(c)) => format!("#\\u{{{:x}}}", *c as u32),
                        };
                        let pattern = if args.is_empty() {
                            name
                        } else {
                            format!("({name} {})", args.join(" "))
                        };
                        witness.insert(col, pattern);
                        missing.push(witness);
                        if missing.len() == 5 {
                            return Err(missing);
                        }
                    }
                    continue;
                }
            };
            arms.push(match head {
                Head::Ctor(ctor) => CoreCaseArm::Ctor {
                    ctor,
                    binders,
                    body,
                },
                Head::Lit(lit) => CoreCaseArm::Lit { lit, body },
            });
        }
        let default = if complete {
            None
        } else {
            let mut selected = vec![];
            for row in &rows {
                if !row.pats[col].wild() {
                    continue;
                }
                let mut row = row.clone();
                if let Pat::Bind(id, t) = row.pats.remove(col) {
                    row.aliases.push((id, t, scrutinee.clone()))
                }
                selected.push(row)
            }
            let cols = cols
                .into_iter()
                .enumerate()
                .filter(|(i, _)| *i != col)
                .map(|(_, x)| x)
                .collect();
            match self.compile_matrix(cols, selected) {
                Ok(body) => Some(Box::new(body)),
                Err(witnesses) => {
                    for mut witness in witnesses.into_iter().take(5 - missing.len()) {
                        witness.insert(col, "_".into());
                        missing.push(witness);
                    }
                    None
                }
            }
        };
        if !missing.is_empty() {
            return Err(missing);
        }
        Ok(CoreExpr::Case {
            scrutinee: Box::new(scrutinee),
            scrutinee_ty: ty,
            result_ty: self.result.clone(),
            arms,
            default,
            span: self.span,
        })
    }
}
