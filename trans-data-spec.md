See model.md.
See TrainDataCollectorSpec.md

Gamemode is defined via CLI
Read all .parquet files in the folder (recursively) specified via CLI

1. Downsampling (from 20Hz to 5Hz)
  - Just take every 4th packet.
  - If a swing or hit occured during that time, the flag should be true.
2. Split train and test data
  - to ensure that the test data is new to the model, use big random chunks for train/test data such that the model does not know the seconds before or after the test sequence.
3. Sequence extraction
  - Extract sequences of player movement. For example there is a player id 10 in time step 30, 31 and 32, it is considered a sequence.
  - A sequence is broken if the player is moving > 2 blocks per timestep. In that case, the sequence should be ended and a new one started.
4. Data Preprocessing (-> convert the data to the desired format, see model.md)
5. Data Filtering
  - Filtering the entire sequences
    - max. 5% of the sequences may contain players not moving out of a 1x2x1 (XYZ) area
    - max. 10% of the sequences may contain players not moving out of a 5x1x5 (XYZ) area
  - In a sequence, the player may only stand still (move less by 0.15 blocks) for max. 20s
    - if in a sequence this limit is reached, the standnig should be cut out and the sequence split into two sequences (before and after the cutout)
5. Train data generation
  - Generate sample-sequences for the training process between 2s and 10s
    - Each of those sample-sequence should contain 4 random timestaps with the future labels (future position)
  - In the final training data output the sample-sequence length and the time deltas of the future labels of those sequences should be distributed uniformly
  - Each player frame should only be in two sequences at the same time (if a negible number of frames are in more than two sequences at once, that is fine)
  - final filtering
    - max. 10% of train data may be the player not moving out of a 2x2 area
6. Output the train data to compressed parquet
