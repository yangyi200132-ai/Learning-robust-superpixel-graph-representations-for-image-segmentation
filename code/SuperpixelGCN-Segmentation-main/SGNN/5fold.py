
import numpy as np
import os

np.random.seed(42)

indices = np.arange(5)
np.random.shuffle(indices)   # 固定乱序


base_dir = "./SGNN"
os.makedirs(base_dir, exist_ok=True)
shuffle_path = os.path.join(base_dir, "shuffle_670_idx.txt")
np.savetxt(shuffle_path, indices, fmt="%d")

print(f"Shuffle indices saved -> {shuffle_path}")

folds = np.array_split(indices, 5)

for i in range(5):
    if i == 0:
        train_idx = np.concatenate([folds[0], folds[1], folds[2]]) 
        val_idx   = folds[3]                                         
        test_idx  = folds[4]                                        

    elif i == 1:
        train_idx = np.concatenate([folds[1], folds[2], folds[3]]) 
        val_idx   = folds[4]                                      
        test_idx  = folds[0]                                         

    elif i == 2:
        train_idx = np.concatenate([folds[2], folds[3], folds[4]])  
        val_idx   = folds[0]                                      
        test_idx  = folds[1]                                        

    elif i == 3:
        train_idx = np.concatenate([folds[0], folds[3], folds[4]])  
        val_idx   = folds[1]                                       
        test_idx  = folds[2]                                        

    elif i == 4:
        train_idx = np.concatenate([folds[0], folds[1], folds[4]])  
        val_idx   = folds[2]                                         
        test_idx  = folds[3]                                         

    save_dir = os.path.join(base_dir, f"uavtrain-val-test-record{i+1}")
    os.makedirs(save_dir, exist_ok=True)

    train_path = os.path.join(save_dir, f"uavtrain{i+1}_idx.txt")
    val_path   = os.path.join(save_dir, f"uavval{i+1}_idx.txt")
    test_path  = os.path.join(save_dir, f"uavtest{i+1}_idx.txt")

    np.savetxt(train_path, train_idx, fmt="%d")
    np.savetxt(val_path, val_idx, fmt="%d")
    np.savetxt(test_path, test_idx, fmt="%d")

    print(f"Fold {i+1} done:")
    print(f"  train -> {train_path} ({len(train_idx)})")
    print(f"  val   -> {val_path} ({len(val_idx)})")
    print(f"  test  -> {test_path} ({len(test_idx)})")