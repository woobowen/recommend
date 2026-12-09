# LETTER Instruments A0

The unit `llama-letter-instruments-a0-42` uses the original LETTER Instruments item, interaction and SID files with the seed 42 A0 best adapter at step 8240. `llama_asset_cpu.json` records a fresh, CPU-only readback from the historical E deployment at `7fee441bcebc86be64caefa5a2699420b30611c7`. It verifies the actual adapter SHA-256, bundled LETTER collation and catalogue. The exact command and output scope are given below. Current training startup repeats strict E asset identity and model loading checks. The full Hugging Face base shards are identified by a prior full integrity receipt, with current sizes and timestamps checked when loading.

The 9,922 items map to 9,897 distinct full SIDs with 23 collision groups. Actor validity and exactness refer to complete SID token tuples. Native generation retains the published exact-SID metrics and the official CCE item-weighted metrics. Catalogue membership enters the training objective after all four positions are generated.

## Training and reference

`llama_route.Route` inherits the published E Int8 training implementation, using model revision `4782ad278652c7c71b72204d462d6d01eaaf7549`, BF16 math, and the 450 active FP32 tensors from the B0 adapter. The active set contains the 448 LoRA tensors and separate embedding and lm-head matrices. Immutable Int8 decoder weights are shared with reference forwards. The reference swaps all active matrices to independent frozen B0 storage under `no_grad` before training graphs are constructed, then restores the current actor storage. One route instance per process is sufficient for independent methods when the actor is reset byte-for-byte and optimizer, RNGs and data cursor are reinitialized per method. E's FastChat and FA2 patches are process-global.

Gold NTP uses the original LETTER T=0.8 full vocabulary loss on the four SID tokens and EOS, with prompt labels masked. Histories are truncated by the original LETTER loader at 20 items and use the original prompt templates. The effective optimizer batch of four windows uses the native per-window minibatches. The additional route preflight checks the shortest, median and longest observed history lengths and verifies an alternate gold target leaves each actor prompt unchanged.

Both actor generators use conditional T=1 distributions on supports of 150, 256, 256 and 256 token IDs. Sampling uses the E cache path and retains every occurrence. Training beam uses width G=20 and one prompt prefill. It retains its four per-token log probabilities as well as their implied sum for ranking. The cache decodes only retained prefixes and uses width-one Int8 calls, preserving the original rule that BitsAndBytes outlier selection cannot be influenced by another candidate's activation. The common objective centers over all 20 candidates before E's five-candidate scoring chunks. EOS is supervised by gold NTP and generated at evaluation.

## Evaluation

The route wrapper calls the published E native evaluator in a fresh process, with the eager causal decoder, BF16 unquantized model, original beam-20 and EOS protocol, prompt ID 0, and LETTER Shuffle V2 seed 42. V2 permutes tokens only within the verified history occurrence. Its hash key and identity permutations come from the bundled implementation. The bounded validation users are evenly spaced rows from E's frozen validation axis. For four users the original indexes are 0, 6193, 12386 and 18579, with 17, 4, 18 and 5 history items. The wrapper checks each condition against its exact frozen user, target, history and input prompt. Normal generation supplies Normal validation when the five conditions use the same validation users. All five use the same saved actor and native ranking budget. LLaMA training beam uses the T=1 positional-only score defined above. Evaluation uses the author's original generation path.

## Asset receipt and historical resource anchors

The current CPU receipt comes from running the following on `new-server`. This only loads asset metadata and tokenizers and hashes the original adapter and data files.

```sh
cd /data/bwwu/experiment-e-prep/releases/7fee441bcebc86be64caefa5a2699420b30611c7
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /data/bwwu/envs/letter-20261110/bin/python experiments/experiment_e/verify_llama.py
```

The historical E step-64 checkpoint occupies 3,476,664,703 bytes (3.24 GiB) with optimizer state. A sequential eight-method run retaining one such checkpoint per method needs about 26 GiB for checkpoints. Full optimizer snapshot and atomic save need additional temporary space. Historical E's reported 212.16 seconds per recent training update, one earlier BF16 load of 117.10 seconds, and 22,184 MiB observed BF16 validation board peak are scheduling evidence only. IPA configuration estimates require IPA measurements for sampling and beam. Single-instance checks provide no measurements for the future three-process study.
