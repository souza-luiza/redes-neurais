import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

import copy

SEED = 42
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32

data_transform = transforms.Compose([transforms.ToTensor()]) # converte imagens do dataset para tensores pytorch

full_train_dataset = datasets.CIFAR10(root="./data", train=True, transform=data_transform, download=True) # 50.000 imagens de treino total

# divide-se o treino em treino e validação:
train_size = int(0.8 * len(full_train_dataset)) # 40.000 imagens de treino
val_size = len(full_train_dataset) - train_size # 10.000 imagens de validação

train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

test_dataset = datasets.CIFAR10(root="./data", train=False, transform=data_transform, download=True) # 10.000 imagens de teste

# DataLoaders para três conjuntos:
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True) # somente embaralhar o treino
val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

class MLP(nn.Module):
  def __init__(self, input_size=3*32*32, hidden_size1=256, hidden_size2=128, num_classes=10):
    super().__init__()

    self.flatten = nn.Flatten()
    self.fc1 = nn.Linear(input_size, hidden_size1)
    self.fc2 = nn.Linear(hidden_size1, hidden_size2)
    self.fc3 = nn.Linear(hidden_size2, num_classes)
    self.leakyrelu = nn.LeakyReLU()

  def forward(self, x):
    x = self.flatten(x)
    outfc1 = self.leakyrelu(self.fc1(x))
    outfc2 = self.leakyrelu(self.fc2(outfc1))
    output = self.fc3(outfc2)
    return output

model = MLP().to(device)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total de parâmetros treináveis: {total_params:,}".replace(",", "."))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 20

historico_train_loss = []
historico_val_loss = []

# ------------------------------------------
melhor_estado = None
best_val_loss = float('inf')
melhor_epoca = 0
# ------------------------------------------

for epoch in range(epochs):
  model.train()

  total_train_loss = 0
  acertos_treino = 0
  total_treino = 0

  for x, y in (train_loader):
    x, y = x.to(device), y.to(device)

    optimizer.zero_grad() # para nao armazenar os gradientes dos lotes anteriores

    output = model(x)

    loss = criterion(output, y)

    # retropropagação
    loss.backward() # calcula quanto cada peso da rede contribuiu para erro final
    optimizer.step() # usa valores calculados para atualizar pesos na direção correta

    total_train_loss += loss.item()

    # calcula acertos do lote:
    _, preditos = torch.max(output, 1) # pega a classe com maior nota
    acertos_treino += (preditos == y).sum().item()
    total_treino += y.size(0)

  avg_train_loss = total_train_loss / len(train_loader)
  acc_treino = 100 * acertos_treino / total_treino

  model.eval()

  total_val_loss = 0
  acertos_val = 0
  total_val = 0

  with torch.no_grad():
    for x_val, y_val in (val_loader):
      x_val, y_val = x_val.to(device), y_val.to(device)

      output_val = model(x_val)
      loss_val = criterion(output_val, y_val)
      total_val_loss += loss_val.item()

      # calcula acertos da validacao:
      _, preditos_val = torch.max(output_val, 1)
      acertos_val += (preditos_val == y_val).sum().item()
      total_val += y_val.size(0)

  avg_val_loss = total_val_loss / len(val_loader)
  acc_val = 100 * acertos_val / total_val

  historico_train_loss.append(avg_train_loss)
  historico_val_loss.append(avg_val_loss)

  if avg_val_loss < best_val_loss:
    best_val_loss = avg_val_loss
    melhor_estado = copy.deepcopy(model.state_dict()) # Faz uma cópia real dos pesos atuais
    melhor_epoca = epoch
    print(f"--> Novo melhor modelo encontrado na Época {epoch + 1}! Erro de Validação: {avg_val_loss:.6f}. Salvo com sucesso.")

  print(f"Epoch [{epoch + 1}/{epochs}] | Train_Loss: [{avg_train_loss:.6f}] (Acc: {acc_treino:.2f}%) | Val_Loss: [{avg_val_loss:.6f}] (Acc: {acc_val:.2f}%)")


# FASE DE TESTE
if melhor_estado is not None:
    model.load_state_dict(melhor_estado)

model.eval() # modo de avaliacao

acertos_test = 0
total_test = 0
total_test_loss = 0

with torch.no_grad(): # sem calcular gradientes
    for x_test, y_test in test_loader:
        x_test, y_test = x_test.to(device), y_test.to(device)

        output_test = model(x_test)
        loss_test = criterion(output_test, y_test)
        total_test_loss += loss_test.item()

        _, preditos = torch.max(output_test, 1)
        acertos_test += (preditos == y_test).sum().item()
        total_test += y_test.size(0)

avg_test_loss = total_test_loss / len(test_loader)
acc_test = 100 * acertos_test / total_test

print("\n================ AVALIAÇÃO FINAL ================")
print(f"Melhor modelo veio da Época: {melhor_epoca}")
print(f"Loss Final no Conjunto de Teste: {avg_test_loss:.4f}")
print(f"Acurácia no Conjunto de Teste: {acc_test:.2f}%")
print("=================================================")