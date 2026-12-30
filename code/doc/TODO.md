Number of predictions metric
 lends itself to analysis that attacker can not fool.
 Show worst case and how prevelant that 9x miss classificatino is.

 To fool an attack always having two+ predictions,
    need to missclassify all 9 of the obscured networks.
  How often does that occur.


# Latest


- Check in

- Adapt pre trained to imagenette
  - Get lower layers
  - Add smaller head
  - save that model

- Add striding to occlude

- For none to larger occludes:
  - Train model with random occludes
  - Measure occluded accuracy
  - Measure defense with occlude grid





# Later

- Fashion fixt to use Conv-BN-Activation.