### Topic 12. Statistically guaranteed evaluation, quantization, and efficient inference for language models

This topic combines uncertainty quantification with coverage guarantees and efficient inference techniques (quantization, speculative decoding), applied to evaluating and deploying language models on Vietnamese multiple-choice exams.

**A. Method development and implementation**

1. Implement a multiple-choice evaluation framework based on the log-probabilities of the options, with permutation of the option order to measure position bias.
2. Implement split conformal prediction for multiple-choice outputs with the nonconformity score $s(x, y) = 1 - \hat p(y \mid x)$, and the adaptive variant APS.
3. Implement post-training group-wise weight quantization at 8 bits and 4 bits, symmetric and asymmetric; measure reconstruction error per layer.
4. Implement speculative decoding with a small draft model and a large target model sharing a tokenizer; verify empirically that the output distribution is unchanged.

**B. Theoretical proofs**

1. (Conformal prediction) Suppose $(X_i, Y_i)_{i=1}^{n+1}$ are exchangeable and $\hat q$ is the $\lceil(n+1)(1-\alpha)\rceil$-th value among the sorted calibration scores. Prove that the set $\mathcal{C}(x) = \{y : s(x, y) \le \hat q\}$ satisfies
   $$1 - \alpha \le \Pr\big(Y_{n+1}\in\mathcal{C}(X_{n+1})\big) \le 1 - \alpha + \frac{1}{n+1},$$
   where the upper bound requires the scores to be almost surely distinct.
2. (Speculative decoding) For a draft distribution $q$ and a target distribution $p$ on a finite vocabulary, consider the rule: draw $x \sim q$, accept with probability $\min\{1, p(x)/q(x)\}$; if rejected, sample from the distribution proportional to $(p - q)_+$. Prove that the output token has exactly the distribution $p$ and that the acceptance probability equals $1 - d_{\mathrm{TV}}(p, q)$.
3. With an independent acceptance rate $a$ and $\gamma$ draft tokens per round, prove that the expected number of tokens produced per call of the target model equals $(1 - a^{\gamma+1})/(1 - a)$.
4. (Quantization) For a uniform quantizer with step $\Delta$ and the assumption that the error is uniformly distributed on $[-\Delta/2, \Delta/2]$, prove that the mean squared error equals $\Delta^2/12$; prove that for each row $w$ and input $x$: $|w^\top x - \hat w^\top x| \le \frac\Delta2\|x\|_1$, and explain from this why outliers in the activations increase the error.
5. Prove that the key–value cache (KV cache) of a sequence of length $n_{\mathrm{ctx}}$ occupies $2\,n_{\mathrm{layer}}\,n_{\mathrm{ctx}}\,n_{\mathrm{kv}}\,d_{\mathrm{head}}\,b$ bytes, with $b$ bytes per element and $n_{\mathrm{kv}}$ key–value heads; compare standard multi-head attention with grouped-query attention (GQA).
6. (McNemar test) When comparing two models on the same $n$ questions, prove that under the hypothesis that the two models have the same accuracy, the number $n_{10}$ of questions only the first model answers correctly, conditional on $n_{10} + n_{01}$, follows $\mathrm{Bin}(n_{10} + n_{01}, 1/2)$; explain why a paired test is more powerful than comparing two independent proportions.

**C. Exercises**

1. Compute the weight memory and KV cache for serving a 7-billion-parameter model (32 layers, $d_{\mathrm{model}} = 4096$, context of 4,096 tokens) at FP16, INT8, and INT4; compare with a 16 GB GPU.
2. Quantize by hand the vector $w = (0.12, -0.5, 0.31, 2.4)$ at 4-bit symmetric with a scale from the maximum absolute value; compute the error; repeat after separating the outlier value.
3. With $a = 0.8$ and $\gamma \in \{2, 4, 8\}$, compute the expected number of tokens per round and the theoretical speedup when the cost of each draft-model call is 5% of the target model.
4. Given 20 nonconformity scores on a calibration set (provided by the instructor), compute the threshold $\hat q$ with $\alpha = 0.1$ and the prediction set for a new question.

**D. Real-world application: Evaluating and deploying language models on Vietnamese multiple-choice exams**

1. *Data collection:* collect the public official exam papers and answer keys of the national high-school graduation exam, along with public sample papers of competency-assessment exams, at least 3,000 multiple-choice questions; standardize the format; tag subject, exam year, and difficulty level.
2. *Contamination control:* separate out questions published after the model's training-data cutoff; create paraphrased variants and option permutations; compare accuracy between original questions and variants to detect memorization.
3. *Guaranteed evaluation:* evaluate at least three open-source models; report accuracy with confidence intervals and paired comparison by the McNemar test; build conformal prediction sets with $\alpha \in \{0.05, 0.1\}$ and check the empirical coverage by subject.
4. *Efficient deployment:* compare FP16, INT8, and INT4 in accuracy, calibration (ECE), latency, and memory; measure the speedup of speculative decoding on questions requiring long reasoning.
5. *Analysis:* identify subjects and question types with high uncertainty; propose a decline-to-answer rule based on the size of the prediction set.

