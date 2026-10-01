## during generation, the future tokens don't exist yet. So why use causal mask?
self attention theoritically do:- 
The  → The, cat, sat
cat  → The, cat, sat
sat  → The, cat, sat

- That means "The" can attend to "cat" and "sat", tokens that occur after it.
- For an autoregressive gpt, that's forbidden.