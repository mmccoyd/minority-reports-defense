# Trainer model

Trains a provided client model, (image, sparse) -> class logit, on sparse input.

# Use

```
import train

client_model = Foo()  # (image, sparse) -> class logits

trainer = train.TrainerModel(client_model, ...)
trainer.compile(...)
trainer.fit(...)

logits = client_model([image, sparse])
```
