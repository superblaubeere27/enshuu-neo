# 1. Project Objective

Development of a Deep Learning system designed to predict the future position of a Minecraft player within a variable time horizon Y. The system must provide both a coordinate prediction and a mathematically grounded uncertainty measure (σ).
# 2. Data Specification & Preprocessing
Training and inference operate at 5 Hz (every 4th tick) to reduce redundancy and extend the effective temporal horizon.

## 2.2 Feature Encoder Input (per Timestep/Token)
- Input CNN (15x15 with input 8 channels)
    - Floor map (-> a single channel)
    - Ceil map (-> a single channel)
    - POI Map (-> load 6 wide embeddings from it)
- Delta_Pos (to last timestamp)
    - relative to player view! (rotate with the current rotation vector)
- delta pos from the last frame in the context
  - relative to the last frame's player's view.
- current velocity (|Delta_Pos|)
- Delta_Rotation (to last timestamp)
- Absolute Rotation
- isSneaking, isUsingItem, isOnGround, wasHit
- closestArrow (if available, relative to the players view)
  - direction (normalized X,Y,Z vector)
  - distance to the arrow
- mainHandCategory + offHandCategory
  - both should be resolved by 8 wide embeddings and concatenated
## 2.3 Prediction Head inputs
- Feature encoder output
- prediction horizon (Y from 1 to 15 time frames; what time point in future should be predicted?)
- game mode (a 16 wide embedding) for the game mode of the current frame
# 3. Rough architecture
- Feature Encoder (a Transformer) using RoPE
- A Prediction Head (Query MLP) with MDN outputs
- output mixture logits, K component means, and K component std-devs (via softplus)
- Loss MDN-NLL (supports multimodal futures)

