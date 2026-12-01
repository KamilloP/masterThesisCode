open NodeData

type reponse_goal = {
  hyps : hyp list;  
  of_type : constr;
}
[@@deriving to_yojson]

type proof_response = {
  text_range : Lang.Range.t;
  goals : reponse_goal list;
  goals_other : other_goals;
  response_type : NodeData.node_type;
  response : string;
}
[@@deriving to_yojson]

type nice_cnst = {
  name : string;
  of_type : constr;
}
[@@deriving to_yojson]

let cnst_to_nice (c : NodeData.cnst) : nice_cnst = { name = c.name; of_type = c.of_type }

type proof = {
  name : string;
  consts : nice_cnst list;
  responses : proof_response list;
}
[@@deriving to_yojson]

type output = {
  error_count : int;
  proofs : proof list;
}
[@@deriving to_yojson]



let rec two_map_until (mapfun : 'a -> 'a -> 'b) (condfun : 'a -> 'a -> bool) (inlist : 'a list) : 'b list =
  match inlist with
    | fst :: scnd :: rest -> if condfun fst scnd
        then (mapfun fst scnd) :: (two_map_until mapfun condfun (scnd :: rest))
        else []
    | _ -> []

let rec tail_map (mapfun : 'a list -> 'b) (inlist : 'a list) : 'b list =
  match inlist with
    | head :: tail -> (mapfun (head :: tail)) :: (tail_map mapfun tail)
    | [] -> []

let try_extract_proof (consts : nice_cnst list ) (nodes : node_data list) : proof option =
  let resp = match nodes with
    | [] -> None
    | head :: tail -> if head.ntype == Lemma_def
      then Some ((two_map_until (
        fun (x : node_data) y -> { goals = List.map (
          fun (g : goal_state) -> { hyps = g.hyps; of_type = g.of_type }
          ) x.goals; response = y.raw; response_type = y.ntype; text_range = y.range;
          goals_other = x.goals_other }
        ) (fun x _ -> x.ntype != Proof_end) (head :: tail)), head.nname)
      else None
  in

  Option.map (fun ((a, b) : (proof_response list) * (string option)) -> { name = Option.default "???" b; consts; responses = a}) resp



let extract_proofs (global_consts : cnst list) (all_nodes : node_data list) : output = 
  let rec ext_prf (currnet_consts : nice_cnst list) (nodes_left : node_data list) : proof list =
    match nodes_left with
      | [] -> []
      | head :: tail ->
        let maybe_proof = try_extract_proof currnet_consts nodes_left in
        let new_current_consts = match head.nname with
          | Some nname -> let news = List.map cnst_to_nice (List.filter (fun (x : cnst) -> x.name == nname) global_consts) in
            List.append news currnet_consts
          | _ -> currnet_consts
        in
        let of_tail = ext_prf new_current_consts tail in
        match maybe_proof with
          | Some p -> p :: of_tail
          | None -> of_tail
    
  in

  let proofs = ext_prf [] all_nodes in

  let error_count = List.fold_left (fun acc (n : node_data) -> acc + n.error_count) 0 all_nodes in

  { error_count; proofs }