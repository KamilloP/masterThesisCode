let binder_name (na : Names.Name.t Constr.binder_annot) : string =
  match Context.binder_name na with
  | Names.Name id -> Names.Id.to_string id
  | Names.Anonymous -> "_"

(* Those are variables like "RocqLspExamples.ex0.42", which are related to specific
   files and are not useful for tactic prediction.
   That's why we record only the Sorts type. *)
let sort_str (s : Sorts.t) : string =
  if Sorts.is_sprop s then "SORT:SProp"
  else if Sorts.is_prop s then "SORT:Prop"
  else if Sorts.is_set s then "SORT:Set"
  else "SORT:Type"

let proj_str (p : Names.Projection.t) : string =
  "PROJ:" ^ Names.Constant.to_string (Names.Projection.constant p)

(* Keep the array of binders, so we can resolve DeBrujin indexes
   back to their binders. *)
let push_binders (arr : Names.Name.t Constr.binder_annot array) (ctx : string list) : string list =
  List.rev_append (List.map binder_name (Array.to_list arr)) ctx

let resolve_rel (ctx : string list) (n : int) : string =
  match List.nth_opt ctx (n - 1) with
  | Some name -> "VAR:" ^ name
  | None      -> Printf.sprintf "REL:%d" n

let rec tokenize_ctx (ctx : string list) (c : Constr.t) : string list =
  match Constr.kind c with
  (* ----- Leaves ----- *)
  | Rel n ->
    [ resolve_rel ctx n ]
  | Var id ->
    [ "VAR:" ^ Names.Id.to_string id ]
  | Meta n ->
    [ Printf.sprintf "META:%d" n ]
  | Evar (ev, _) ->
    [ Printf.sprintf "EVAR:%d" (Evar.repr ev) ]
  | Sort s ->
    [ sort_str s ]
  | Int n ->
    [ "INT:" ^ Uint63.to_string n ]
  | Float f ->
    [ "FLOAT:" ^ Float64.to_string f ]
  | String s ->
    [ "STR:" ^ Pstring.to_string s ]
  | Const (c, _) ->
    [ "CONST:" ^ Names.Constant.to_string c ]
  | Ind ((mi, i), _) ->
    [ Printf.sprintf "IND:%s:%d" (Names.MutInd.to_string mi) i ]
  | Construct (((mi, i), j), _) ->
    [ Printf.sprintf "CTOR:%s:%d:%d" (Names.MutInd.to_string mi) i j ]
  (* ----- Projection: leaf + one child ----- *)
  | Proj (p, _, c) ->
    proj_str p :: tokenize_ctx ctx c
  (* ----- Cast ----- *)
  | Cast (t, _, ty) ->
    "CAST" :: "(" :: tokenize_ctx ctx t
    @ [ "," ] @ tokenize_ctx ctx ty @ [ ")" ]
  (* ----- Binders: domain stays in outer ctx; body gets extended ctx ----- *)
  | Prod (na, t, u) ->
    let name = binder_name na in
    "PROD" :: ("BIND:" ^ name) :: "(" :: tokenize_ctx ctx t
    @ [ "," ] @ tokenize_ctx (name :: ctx) u @ [ ")" ]
  | Lambda (na, t, b) ->
    let name = binder_name na in
    "LAM" :: ("BIND:" ^ name) :: "(" :: tokenize_ctx ctx t
    @ [ "," ] @ tokenize_ctx (name :: ctx) b @ [ ")" ]
  | LetIn (na, v, ty, b) ->
    let name = binder_name na in
    "LET" :: ("BIND:" ^ name) :: "(" :: tokenize_ctx ctx v
    @ [ "," ] @ tokenize_ctx ctx ty
    @ [ "," ] @ tokenize_ctx (name :: ctx) b @ [ ")" ]
  (* ----- Application ----- *)
  | App (f, args) ->
    "APP" :: "(" :: tokenize_ctx ctx f
    @ List.concat_map (fun a -> "," :: tokenize_ctx ctx a) (Array.to_list args)
    @ [ ")" ]
  (* ----- Pattern match ----- *)
  | Case (ci, _, _, ret, _, scrut, brs) ->
    let mi, i = ci.ci_ind in
    let _ =
      let (ret_binders, _ret_ty), _ = ret in
      push_binders ret_binders ctx
    in
    Printf.sprintf "CASE:%s:%d" (Names.MutInd.to_string mi) i
    :: "(" :: tokenize_ctx ctx scrut
    @ List.concat_map
        (fun (br_binders, br_body) ->
          "," :: tokenize_ctx (push_binders br_binders ctx) br_body)
        (Array.to_list brs)
    @ [ ")" ]
  (* ----- Fixpoints ----- *)
  | Fix ((recs, which), (binders, types, bodies)) ->
    let n = Array.length binders in
    let names = Array.map binder_name binders in
    let fix_ctx = List.rev_append (Array.to_list names) ctx in
    Printf.sprintf "FIX:%d" which
    :: "("
    :: List.concat
         (List.init n (fun j ->
              [ "BIND:" ^ names.(j); Printf.sprintf "REC:%d" recs.(j) ]
              @ tokenize_ctx ctx types.(j)
              @ [ "," ]
              @ tokenize_ctx fix_ctx bodies.(j)))
    @ [ ")" ]
  | CoFix (which, (binders, types, bodies)) ->
    let n = Array.length binders in
    let names = Array.map binder_name binders in
    let cofix_ctx = List.rev_append (Array.to_list names) ctx in
    Printf.sprintf "COFIX:%d" which
    :: "("
    :: List.concat
         (List.init n (fun j ->
              [ "BIND:" ^ names.(j) ]
              @ tokenize_ctx ctx types.(j)
              @ [ "," ]
              @ tokenize_ctx cofix_ctx bodies.(j)))
    @ [ ")" ]
  (* ----- Primitive arrays ----- *)
  | Array (_, vals, def, ty) ->
    "ARRAY" :: "(" :: tokenize_ctx ctx def
    @ [ "," ] @ tokenize_ctx ctx ty
    @ List.concat_map (fun a -> "," :: tokenize_ctx ctx a) (Array.to_list vals)
    @ [ ")" ]

(* Public entry point. *)
let tokenize (c : Constr.t) : string list = tokenize_ctx [] c
