(************************************************************************)
(*         *   The Coq Proof Assistant / The Coq Development Team       *)
(*  v      *         Copyright INRIA, CNRS and contributors             *)
(* <O___,, * (see version control and CREDITS file for authors & dates) *)
(*   VV/  **************************************************************)
(*    //   *    This file is distributed under the terms of the         *)
(*         *     GNU Lesser General Public License Version 2.1          *)
(*         *     (see LICENSE file for the text of the license)         *)
(************************************************************************)

(************************************************************************)
(* SerAPI: Coq interaction protocol with bidirectional serialization    *)
(************************************************************************)
(* Copyright 2016-2019 MINES ParisTech -- License LGPL 2.1+             *)
(* Copyright 2019-2023 Inria           -- License LGPL 2.1+             *)
(* Written by: Emilio J. Gallego Arias and others                       *)
(************************************************************************)

module ERelevance : sig
  type t = EConstr.ERelevance.t
  [@@deriving sexp,yojson,hash,compare]
end

module ESorts : sig
  type t = EConstr.ESorts.t
  [@@deriving sexp,yojson,hash,compare]
end

type t = EConstr.t
  [@@deriving sexp,yojson,hash,compare]

type existential = EConstr.existential
[@@deriving sexp]

type constr = t
  [@@deriving sexp,yojson,hash,compare]

type types = t
[@@deriving sexp]

type unsafe_judgment = EConstr.unsafe_judgment
[@@deriving sexp]

type 'a puniverses = 'a EConstr.puniverses
[@@deriving sexp]
