# CPU pilot protocol

This is an exploratory pilot for the memory and refinement hypotheses in Hone.
It leaves the Scale-1 preregistration unchanged. A development run at seed 5
used short depths 4 and 8 to check learning. The reported runs use seeds 17,
29 and 43. Freeze the following comparisons before inspecting held-out scores.

* Use the same training batches across arms. Run 30 cycles of all 12 task
  and depth pairs, 32 examples per update. Evaluate 128 fresh draws per seed
  and cell. Score exact final words after free rollout. Shuffle entire target
  rows within training batches and retrain each architecture from the same
  initialization for the null. All three answer marginals are uniform (25%).
* For each of clean A, A with 64 colliding writes, and B, pool depths 16,
  32 and 64 equally over seeds. Require at least ten percentage points over
  **each** of CoT and GRU and a twofold reduction in median batch-one latency
  or emitted words including the answer. Report both costs. The joint gate
  needs a pass on A (clean or attacked) **and** B. Report direct as well.
* On C, measure every integer depth from 1 through 12 and all three long
  depths. Separate the first lost word from the first positive pooled
  CoT-minus-slots gap following a nonpositive gap. Report paired counts,
  including reversals. A missing crossing is a possible result.
* Replay slot training at seed 17 exactly. Require a single full CPU
  Inductor graph per sampled task shape, zero breaks and maximum absolute
  logit error strictly below 1e-5.
