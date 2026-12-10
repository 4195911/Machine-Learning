import numpy as np

class Dataset:
	def __init__(self):
		self.path = "shakespeare.txt"
		self.data = ""
	
	def load_data(self):
		with open(self.path, "r", encoding="utf-8") as file:
			self.data = file.read()

class Tokenization:
	def __init__(self, ds):
		self.data = ds.data
		self.stoi = {}
		self.itos = {}
		self.chars = []
		self.tokens = []
		self.training_data = []
		self.validation_data = []
	
	def build_stoi(self):
		self.chars = sorted(set(self.data))
		for k, v in enumerate(self.chars):
			self.stoi[v] = k
	
	def build_itos(self):
		for k, v in self.stoi.items():
			self.itos[v] = k
	
	def tton(self):
		x = []
		for ch in self.data:
			char = self.stoi[ch]
			x.append(char)
		self.tokens = np.array(x)
	
	def split_data(self):
		cut = int(len(self.tokens) * 0.9)
		self.training_data = self.tokens[:cut]
		self.validation_data = self.tokens[cut:]

class Model:
	def __init__(self, tk):
		self.block = 8
		self.training_data = tk.training_data
		self.validation_data = tk.validation_data
		self.tokens = tk.tokens
		self.training_X = []
		self.training_Y = []
		self.X = []
		self.Y = []
		self.chars = tk.chars
		self.C = np.random.randn(len(self.chars), 10) * 0.01
		self.W1 = np.random.randn(self.block * 10, 100) * np.sqrt(2 / (self.block * 10))
		self.b1 = np.zeros((100,))
		self.W2 = np.random.randn(100, len(self.chars)) * 0.01
		self.b2 = np.zeros((len(self.chars)))
		self.lr = 0.25
		self.stoi = tk.stoi
		self.itos = tk.itos
	
	def prepare_data(self):
		train_cols = []
		val_cols = []
		for i in range(self.block):
			train_cols.append(self.training_data[i:-self.block + i])
			val_cols.append(self.validation_data[i:-self.block + i])
		self.training_X = np.column_stack(train_cols)
		self.training_Y = self.training_data[self.block:]
		self.validation_X = np.column_stack(val_cols)
		self.validation_Y = self.validation_data[self.block:]
	
	def relu(self, z):
		return np.maximum(0, z)
	
	def softmax(self, z):
		exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
		return exp_z / np.sum(exp_z, axis=1, keepdims=True)
	
	def get_batch(self):
		idx = np.random.randint(0, len(self.training_X), size=32)
		X = self.training_X[idx]
		Y = self.training_Y[idx]
		emb = self.C[X]
		flat = emb.reshape(emb.shape[0], -1)
		return flat, X, Y
	
	def training(self, epochs=10001):
		for i in range(epochs):
			flat, X, Y = self.get_batch()
			Z1 = flat @ self.W1 + self.b1
			H1 = self.relu(Z1)
			Z2 = H1 @ self.W2 + self.b2
			H2 = self.softmax(Z2)
			loss = (1 / len(Y)) * np.sum(-np.log(H2[np.arange(len(Y)), Y] + 1e-8))
			dZ2 = H2.copy()
			dZ2[np.arange(len(Y)), Y] -= 1
			dZ2 /= len(Y)
			dW2 = H1.T @ dZ2
			db2 = np.sum(dZ2, axis=0)
			dH1 = dZ2 @ self.W2.T
			dZ1 = dH1 * (Z1 > 0)
			dW1 = flat.T @ dZ1
			db1 = np.sum(dZ1, axis=0)
			dflat = dZ1 @ self.W1.T
			demb = dflat.reshape(-1, self.block, 10)
			dC = np.zeros_like(self.C)
			np.add.at(dC, X, demb)
			self.C -= self.lr * dC
			self.W1 -= self.lr * dW1
			self.b1 -= self.lr * db1
			self.W2 -= self.lr * dW2
			self.b2 -= self.lr * db2
			if i % 10 == 0:
				print(f"Epoch: {i} Loss: {loss}")
		print(f"\nTraining Loss: {loss}")
	
	def validation(self):
		emb = self.C[self.validation_X]
		X = emb.reshape(emb.shape[0], -1)
		Z1 = X @ self.W1 + self.b1
		H1 = self.relu(Z1)
		Z2 = H1 @ self.W2 + self.b2
		H2 = self.softmax(Z2)
		loss = (1 / len(self.validation_Y)) * np.sum(-np.log(H2[np.arange(len(self.validation_Y)), self.validation_Y] + 1e-7))
		print(f"Validation Loss: {loss}")
	
	def sentence(self):
		text = "The need was large" # make sure text size should be equal or bigger than self.block
		x = []
		for c in text:
			char = self.stoi[c]
			x.append(char)
		x = x[-self.block:]
		while True:
			x = np.array(x)
			x = x.reshape(1, -1)
			emb = self.C[x]
			X = emb.reshape(emb.shape[0], -1)
			Z1 = X @ self.W1 + self.b1
			H1 = self.relu(Z1)
			Z2 = H1 @ self.W2 + self.b2
			H2 = self.softmax(Z2)
			probs = H2[0]
			next_char = np.random.choice(len(probs), p=probs)
			x = np.append(x, next_char)
			x = x[-self.block:]
			char = self.itos[next_char]
			text += char
			if len(text) >= 1000:
				break
		return text

np.random.seed(0)
ds = Dataset()
ds.load_data()
tk = Tokenization(ds)
tk.build_stoi()
tk.build_itos()
tk.tton()
tk.split_data()
md = Model(tk)
md.prepare_data()
md.get_batch()
md.training()
md.validation()
text = md.sentence()
print(f"\nText: {text}")