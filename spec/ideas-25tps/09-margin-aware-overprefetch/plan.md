# plan
In the partial-sum lookahead router, compute the logit margin between the k-th selected expert and the (k+1)-th. When margin < theta, also prefetch experts k+1 (and k+2 if margin tiny). Sweep theta; report extra bytes vs misses avoided. Flag-gated.
