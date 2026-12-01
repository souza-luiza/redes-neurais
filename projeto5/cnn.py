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

BATCH_SIZE = 16
#BATCH_SIZE = 32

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

print(f"Tamanho de treino: {len(train_dataset)}")
print(f"Tamanho de validação: {len(val_dataset)}")
print(f"Tamanho de teste: {len(test_dataset)}")

class CNN(nn.Module):
  def __init__(self, input_channels=3, output_conv1=16, output_conv2=32, output_conv3=64, output_conv4=128, hidden_size1=120, hidden_size2=84, kernel_size=3, num_classes=10, img_size=32):
  #def __init__(self, input_channels=3, output_conv1=16, output_conv2=32, output_conv3=64, hidden_size1=120, hidden_size2=84, kernel_size=3, num_classes=10, img_size=32):
    super().__init__()

    self.conv1 = nn.Conv2d(input_channels, output_conv1, kernel_size, padding=1)
    self.pool = nn.MaxPool2d(2, 2)
    self.conv2 = nn.Conv2d(output_conv1, output_conv2, kernel_size, padding=1)
    self.conv3 = nn.Conv2d(output_conv2, output_conv3, kernel_size, padding=1)
    self.conv4 = nn.Conv2d(output_conv3, output_conv4, kernel_size, padding=1)
    self.flatten = nn.Flatten()

    # para 3 camadas com kernel=3, padding=1 e MaxPool(2,2): 32 -> 16 -> 8 -> 4
    #dim_final = img_size // (2 ** 3)  # Resulta em 4
    #flatten_dim = output_conv3 * dim_final * dim_final  # 64 * 4 * 4 = 1024

    # para 4 camadas com kernel=3, padding=1 e MaxPool(2,2): 32 -> 16 -> 8 -> 4 -> 2
    dim_final = img_size // (2 ** 4)  # Resulta em 2
    flatten_dim = output_conv4 * dim_final * dim_final  # 128 * 2 * 2 = 512

    self.fc1 = nn.Linear(flatten_dim, hidden_size1)
    self.fc2 = nn.Linear(hidden_size1, hidden_size2)
    self.fc3 = nn.Linear(hidden_size2, num_classes)

    self.leakyrelu = nn.LeakyReLU()

    self.dropout = nn.Dropout(0.5)

  def forward(self, x):
    out1 = self.pool(self.leakyrelu(self.conv1(x)))
    out2 = self.pool(self.leakyrelu(self.conv2(out1)))
    out3 = self.pool(self.leakyrelu(self.conv3(out2)))
    out4 = self.pool(self.leakyrelu(self.conv4(out3)))
    outflatten = self.flatten(out4) # ou out3
    outfc1 = self.dropout(self.leakyrelu(self.fc1(outflatten)))
    outfc2 = self.dropout(self.leakyrelu(self.fc2(outfc1)))
    output = self.fc3(outfc2)
    return output

model = CNN().to(device)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total de parâmetros treináveis: {total_params:,}".replace(",", "."))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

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

  # --- LÓGICA PARA SALVAR O MELHOR MODELO ---
  if avg_val_loss < best_val_loss:
    best_val_loss = avg_val_loss
    melhor_estado = copy.deepcopy(model.state_dict()) # Faz uma cópia real dos pesos atuais
    melhor_epoca = epoch
    print(f"--> Novo melhor modelo encontrado na Época {epoch + 1}! Erro de Validação: {avg_val_loss:.6f}. Salvo com sucesso.")
  # ------------------------------------------

  print(f"Epoch [{epoch + 1}/{epochs}] | Train_Loss: [{avg_train_loss:.6f}] (Acc: {acc_treino:.2f}%) | Val_Loss: [{avg_val_loss:.6f}] (Acc: {acc_val:.2f}%)")

# --- CÓDIGO DO GRÁFICO ---

plt.figure(figsize=(10, 5))
plt.plot(historico_train_loss, label="Erro de Treino (Train Loss)", linewidth=2)
plt.plot(historico_val_loss, label="Erro de Validação (Val Loss)", linewidth=2)
plt.axvline(x=melhor_epoca, color='red', linestyle='--', linewidth=1.5, label=f"Melhor Época (Época {melhor_epoca})")
plt.title("Evolução do Erro (Loss) durante o Treinamento", fontsize=14)
plt.xlabel("Épocas", fontsize=12)
plt.ylabel("Valor do Erro", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(fontsize=11)
plt.show()

# =========================================================
# FASE DE TESTE FINAL
# =========================================================
if melhor_estado is not None:
    model.load_state_dict(melhor_estado)

model.eval() # modo de avaliacao

acertos_test = 0
total_test = 0
total_test_loss = 0

# listas para a matriz de confusao
todas_predicoes = []
todos_reais = []

with torch.no_grad(): # sem calcular gradientes
    for x_test, y_test in test_loader:
        x_test, y_test = x_test.to(device), y_test.to(device)

        output_test = model(x_test)
        loss_test = criterion(output_test, y_test)
        total_test_loss += loss_test.item()

        _, preditos = torch.max(output_test, 1)
        acertos_test += (preditos == y_test).sum().item()
        total_test += y_test.size(0)

        todas_predicoes.extend(preditos.cpu().numpy())
        todos_reais.extend(y_test.cpu().numpy())

avg_test_loss = total_test_loss / len(test_loader)
acc_test = 100 * acertos_test / total_test

print("\n================ AVALIAÇÃO FINAL ================")
print(f"Melhor modelo veio da Época: {melhor_epoca}")
print(f"Loss Final no Conjunto de Teste: {avg_test_loss:.4f}")
print(f"Acurácia no Conjunto de Teste: {acc_test:.2f}%")
print("=================================================")

# MATRIZ DE CONFUSÃO

classes_cifar10 = [
    'Avião', 'Automóvel', 'Pássaro', 'Gato', 'Cervo',
    'Cachorro', 'Sapo', 'Cavalo', 'Navio', 'Caminhão'
]

cm = confusion_matrix(todos_reais, todas_predicoes)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=classes_cifar10,
    yticklabels=classes_cifar10
)
plt.xlabel('Classe Predita pelo Modelo', fontsize=12)
plt.ylabel('Classe Real', fontsize=12)
plt.title(f'Matriz de Confusão - CIFAR-10 (Acurácia: {acc_test:.2f}%)', fontsize=14)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=300)
plt.show()