# neural network: training and evaluating for validation and test sets
import torch 
from torch import nn
from data_prep import load_data
from sklearn.metrics import roc_auc_score 
import matplotlib
matplotlib.use("Agg")    
import matplotlib.pyplot as plt
import pandas as pa
from model import Net

# making data sets float32 tensors
X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test = load_data()
X_train_t = torch.tensor(X_train_scaled.values, dtype = torch.float32)
X_test_t = torch.tensor(X_test_scaled.values, dtype = torch.float32)
X_val_t = torch.tensor(X_val_scaled.values, dtype = torch.float32)
y_train_t = torch.tensor(y_train.values, dtype = torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test.values, dtype = torch.float32).unsqueeze(1)
y_val_t = torch.tensor(y_val.values, dtype = torch.float32).unsqueeze(1)
print(X_train_t.shape,
      y_test_t.shape,
      X_val_t.shape)
print(X_train_t.dtype)

# training of the neural network model
def train(hidden1=32, hidden2=16, epochs=300, lr=0.001, seed=42, relu=True, verbose=True):
        torch.manual_seed(seed)
        model = Net(hidden1, hidden2, relu)
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr)
        train_losses = []
        val_losses = []
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = loss_fn(model(X_train_t), y_train_t)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val_t), y_val_t)
            model.train()
            val_losses.append(val_loss.item())
            if verbose and epoch % 25 == 0:
                print(epoch, loss.item(), val_loss.item())
        model.eval()
        with torch.no_grad():
            logits = model(X_val_t)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            acc = (preds == y_val_t).float().mean().item()
            auc = roc_auc_score(y_val, probs.squeeze().numpy())
        return model, train_losses, val_losses, acc, auc
model, train_losses, val_losses, acc, auc = train()
print(acc, auc)

# visualizing loss per epoch to see the pattern
plt.plot(train_losses, label = 'Training loss')
plt.plot(val_losses, label = 'Validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss(BCE)')
plt.title('Neural network: training and validation loss')
plt.legend()
plt.savefig('training_curve.png', dpi=150)
plt.close()

# experiment with different hidden layers
sett = [(8, 4), (32, 16), (64, 32), (128, 64)]
rows = []
for (hidden1, hidden2) in sett:
    model, train_losses, val_losses, acc, auc = train(hidden1, hidden2, verbose=False)
    rows.append({
        'hidden1': hidden1,
        'hidden2': hidden2,
        'params': sum(p.numel() for p in model.parameters()),
        'train_loss': train_losses[-1],
        'val_loss': val_losses[-1],
        'acc': acc,
        'auc': auc
    })
table = pa.DataFrame(rows)
print(table)
table.to_csv("experiments.csv", index=False)

# experiment with different seeds
seed_rows = []
confs = [(32, 16), (64, 32)]
for hidden1, hidden2 in confs:
    for seed in range(5):
        model, train_losses, val_losses, acc, auc = train(hidden1, hidden2, seed=seed, verbose=False)
        seed_rows.append({
        'hidden1': hidden1,
        'hidden2': hidden2,
        'seed': seed,
        'params': sum(p.numel() for p in model.parameters()),
        'train_loss': train_losses[-1],
        'val_loss': val_losses[-1],
        'acc': acc,
        'auc': auc
        })
seed_table = pa.DataFrame(seed_rows)
seed_table.to_csv("seed_experiment.csv", index=False)
print(seed_table.groupby(['hidden1', 'hidden2'])[['acc', 'auc', 'val_loss']].agg(['mean', 'std']))

# i choose 32/16, but 64/32 give about the same results. now i experiment with longer training
model, train_losses, val_losses, acc, auc = train(epochs=1500, verbose=False)
print(acc, auc)
plt.plot(train_losses, label = 'Training loss')
plt.plot(val_losses, label = 'Validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss(BCE)')
plt.title('Neural network: longer training(1500 epochs)')
plt.legend()
plt.ylim(0.60, 0.70)
plt.savefig('longer_training.png', dpi=150)
plt.close()
# overfitting happened
best_epoch = val_losses.index(min(val_losses))
print("best epoch:", best_epoch)
print("lowest validation loss:", min(val_losses))
print("validation loss at epoch 1500:", val_losses[-1])

# now we train at said 262 epochs
model, train_losses, val_losses, acc, auc = train(epochs=262, verbose=False)
print("accuracy and auc at 262 epochs:", acc, auc)
# for the final model 300 epochs would be better anyway, 262 is too precise and does not really improve 
# the model

# experiment with ReLUs
model, train_losses, val_losses, acc_relu, auc_relu = train(relu=True, verbose=False)
model, train_losses, val_losses, acc_lin, auc_lin = train(relu=False, verbose=False)
print(acc_relu, acc_lin)
print(auc_relu, auc_lin)
# no ReLU shows worse results

# now we test on the test dataset and use the final model:
# 32/16, ReLU, 300 epochs (chosen on the validation set)
model, train_losses, val_losses, acc, auc = train(32, 16, epochs=300, verbose = False)
model.eval()
with torch.no_grad():
    logits = model(X_test_t)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    test_acc = (preds == y_test_t).float().mean().item()
    test_auc = roc_auc_score(y_test, probs.squeeze().numpy())
print("test accuracy:", test_acc, "test AUC:", test_auc)
torch.save(model.state_dict(), "final_model.pt") # saving the model