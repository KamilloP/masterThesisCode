Proof generator
===================

# Setup
```
curl -fsSL https://raw.githubusercontent.com/ocaml/opam/master/shell/install.sh -o install-opam.sh
bash install-opam.sh
{choose path for opam, e.g. /home/<username>/bin/opam; there were errors with apparmor on entropy, 
but does not matter}
opam init --disable-sandboxing
make opam-switch
eval $(opam env)
make opam-dev-deps {or opam-deps, this is probably better}
make submodules-init
[make submodules-deinit
make submodules-init]
make {no libgmp-dev...}
opam install .
{next time: opam reinstall .}
```

```
eval $(opam env)
```

To see utils:
```
pip install -e
```

# Python training
This folder contains useful python scripts to tokenize, train and generate transformer based model on COQ files.

## Note
`tmp` folder is folder containing temporary files. Program does not remove it.

# Model hyperparameters
Inspired by https://huggingface.co/docs/transformers/model_doc/llama

# TODO
Rename `proof_admitted_reward` to `proof_closed_reward`