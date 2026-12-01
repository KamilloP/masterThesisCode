module Lsp = Fleche_lsp
open Fleche
module NodeData = NodeData
module Output = Output

let dump_goals ~io ~token ~out_file ~(doc : Doc.t) =
  let (_, _) = (io, token) in
  let _ = doc in

  let folder (names : Names.Constant.t) (decl : Declarations.constant_body) (acc : NodeData.cnst list) : NodeData.cnst list =
    let fullname : string = Names.Constant.to_string names in
    let var = Names.Id.to_string (Names.Constant.label names) in
    { fullname; name = var; of_type = { constr_t = decl.const_type } } :: acc
  in
  let global_consts = Environ.fold_constants folder (Global.env ()) [] in

  let f = List.map (NodeData.of_node ~contents:(doc.contents)) doc.nodes in

  let debug_mode = false in

  let oc = open_out out_file in
  let to_print = if debug_mode
    then (String.concat ",\n\n" ((List.map (fun (f : NodeData.node_data) -> Yojson.Safe.pretty_to_string (NodeData.node_data_to_yojson f)) f)))
    else (Yojson.Safe.pretty_to_string (Output.output_to_yojson (Output.extract_proofs global_consts f)))
  in
  (* output_string oc (String.concat "\n" ((List.map (fun (f : NodeData.node_data) -> Yojson.Safe.pretty_to_string (NodeData.node_data_to_yojson f)) f))); *)
  output_string oc to_print;
  close_out oc;
  ()

let dump_ast ~io ~token ~(doc : Doc.t) =
  let uri = doc.uri in
  let uri_str = Lang.LUri.File.to_string_uri uri in
  let lvl = Io.Level.Info in
  Io.Report.msg ~io ~lvl "[goaldump plugin] dumping goals for %s ..." uri_str;
  let out_file_j = Lang.LUri.File.to_string_file uri ^ ".json.tokndump" in
  let () = dump_goals ~io ~token ~out_file:out_file_j ~doc in
  (* let out_file_s = Lang.LUri.File.to_string_file uri ^ ".sexp.goaldump" in *)
  (* let () = dump_goals ~out_file:out_file_s ~doc pp_sexp in *)
  Io.Report.msg ~io ~lvl "[goaldump plugin] dumping ast for %s was completed!"
    uri_str;
  ()

let main () = Theory.Register.Completed.add dump_ast
let () = main ()
