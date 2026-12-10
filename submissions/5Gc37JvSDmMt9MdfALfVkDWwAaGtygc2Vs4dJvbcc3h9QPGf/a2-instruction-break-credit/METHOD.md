# Instruction-break credit, then a second stage

Failure: qwen35-0.8b-think keeps the content of an instruction but drops its form
(length caps, closing tokens, ordering), so the grader sees a break while the
reasoning is right.

Why: the final block credits content completion over constraint satisfaction; the
break token is never suppressed because no contrast pair ever put "kept" and
"broken" in the same prefix.

How to test: build contrast pairs from practice answers that break a stated
instruction versus answers that keep it on the same content, read teacher-forced
log-probs on both (probe.py), and fit a presence penalty over the continued start
(prefix_penalty.py).  Accept the edit only if paired runs on practice move the
break rate without moving content accuracy.

`derive/a2_contrast.py` builds the contrast set and prints its size.
