module Lsp = Fleche_lsp
open Fleche
module LLang = Lang
module Lang = Lsp.JLang

type goals_type = (Environ.env * Evd.evar_map * Evd.econstr, Pp.t) Coq.Goals.reified

type constr = {
  constr_t : Constr.t
}
let constr_t_to_string (c : Constr.t) : string =
  Pp.string_of_ppcmds (Constr.debug_print c)

let constr_to_yojson (c : constr) =
  `String (constr_t_to_string c.constr_t)


type hyp = {
  names : string list; (* list is expectd to contain exactly one item based on experience *)
  of_type : constr
}
[@@deriving to_yojson]

type cnst = {
  fullname : string;
  name : string;
  of_type : constr;
}
[@@deriving to_yojson]


type goal_state = {
  of_type : constr;
  hyps : hyp list; 
}
[@@deriving to_yojson]

type node_type = 
  | Empty
  | Lemma_def
  | Proof_start
  | Tactic
  | Bullet
  | Proof_end
  | Other_node
[@@deriving to_yojson]

type other_goals = {
  stack : ((goal_state list) * (goal_state list)) list;
  shelf : goal_state list;
  given_up : goal_state list;
}
[@@deriving to_yojson]


type node_data = {
  ntype : node_type;
  nname : string option;
  raw : string;
  range : Lang.Range.t;
  goals : goal_state list;
  goals_other : other_goals;
  error_count : int;
}
[@@deriving to_yojson]

let get_goal_state (_dump_constants : bool) (gl : (Environ.env * Evd.evar_map * Evd.econstr) Coq.Goals.Reified_goal.t) : goal_state =
  let (_, evar_map, econstr) = gl.ty in
  let of_type = EConstr.to_constr evar_map econstr in

  let hyps = List.map (fun (hyp : 'a Coq.Goals.Reified_goal.hyp) : hyp ->
    let names = hyp.names in
    let (_, hyp_evar_map, hyp_econstr) = hyp.ty in
    let hyp_constr = EConstr.to_constr hyp_evar_map hyp_econstr in
    { names; of_type = { constr_t = hyp_constr } }
  ) gl.hyps in

  { of_type = { constr_t = of_type }; hyps }


let of_node ~(contents : Contents.t) (node : Doc.Node.t) : node_data =

  let ntype = match node.ast with
    | None -> Empty
    | Some { v; _ } -> match (Coq.Ast.to_coq v).CAst.v.expr with
      | VernacSynPure (VernacStartTheoremProof _) -> Lemma_def
      | VernacSynPure (VernacProof _) -> Proof_start
      | VernacSynPure (VernacEndProof _) -> Proof_end
      | VernacSynPure (VernacBullet _) -> Bullet
      | VernacSynterp (VernacExtend _) -> Tactic
      | _ -> Other_node
  in

  let range = node.range in
  let raw = Fleche.Contents.extract_raw ~contents ~range in
  (*let ast = Option.map (fun n -> n.Doc.Node.Ast.v) node.ast in*)
  let st = node.state in
  let maybegoals = Info.Goals.get_goals ~compact:false ~st in
  (*let en = node.state in*)
  let goalfun = match node.ast with
    | None -> get_goal_state false
    | Some { v; _ } -> match (Coq.Ast.to_coq v).CAst.v.expr with
      | VernacSynPure (VernacProof _) -> get_goal_state false (*  *)
      | _ -> get_goal_state false
  in

  let nname =
    match node.ast with
    | None -> None
    | Some { v; _ } -> match (Coq.Ast.to_coq v).CAst.v.expr with
      | VernacSynPure (VernacStartTheoremProof (_, b)) -> (match b with
        | [((c, _), _)] -> Some (Names.Id.to_string c.v)
        | _ :: _ :: _ -> exit 67
        | [] -> None)
      | VernacSynPure (VernacDefinition (_, (b, _), _)) -> (match b.v with
        | Name id -> Some (Names.Id.to_string id)
        | Anonymous -> None
        )
      | VernacSynPure (VernacFixpoint (_, (_, b :: _))) -> Some (Names.Id.to_string (b.fname.v))
      (* TODO: Inductive *)
      (*| VernacSynPure (VernacInductive (_, (((_, (g, _)), _, _, _e), _) :: _)) -> 
        let ind_name =
          Names.Id.to_string (g.v)
        in
        Some ind_name*)
      | _ -> None
  in

  let goals =
    match maybegoals with
    | Some { goals = g ; stack = _s ; shelf = _sh; given_up = _g; bullet = _b } ->
      List.map (goalfun) g
    | _ -> []
  in

  let goals_other = 
    match maybegoals with
      | Some x -> {
        stack = List.map (fun (x, y) -> (List.map goalfun x, List.map goalfun y)) x.stack;
        shelf = List.map goalfun x.shelf;
        given_up = List.map goalfun x.given_up;
      }  
    | _ -> { stack = []; shelf = []; given_up = [] }
  in

  let error_count = List.fold_left
    (fun (acc : int) (d : Coq.Pp_t.t Lang.Diagnostic.t) -> if d.severity = LLang.Diagnostic.Severity.error then acc + 1 else acc)
    0 node.diags
  in

  { ntype; nname; raw; range; goals; goals_other; error_count }
