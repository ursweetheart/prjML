A.1: implement the evaluation frame
- required knowledge:
 + how model distribute the next token
 + logits -> softmax
 + (B, T, C): shape of tensor
 + batch 
- task to do:
 + understand how the chosen models's tokenizer works (hugginface)
 + run the hugginface model 
 + choose the prompt for those models
 + score log-prob (2 ways): calcualte log-prob of 4 choice A,B,C,D after run, calculate the log-prob of the answer's value 
 + permutation the choices
