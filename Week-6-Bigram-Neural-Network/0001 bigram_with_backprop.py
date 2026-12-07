import numpy as np

class Dataset:
	def __init__(self):
		self.path = "names.txt"
		self.names = []
		self.marked_names = []
	
	def load_names(self):
		with open(self.path, "r", encoding="utf-8") as file:
			self.names = file.read().splitlines()

class ProcessData:
	def __init__(self, ds):
		self.names = ds.names
		self.marked_names = []
		self.stoi = {}
		self.itos = {}
		self.train_xs = []
		self.train_ys = []
		self.train_names = []
		self.validate_names = []
		self.test_names = []
	
	def add_mark(self):
		for name in self.names:
			new_name = "." + name + "."
			self.marked_names.append(new_name)
	
	def build_stoi(self):
		chars = sorted(set("".join(self.marked_names)))
		for k, v in enumerate(chars):
			self.stoi[v] = k
	
	def build_itos(self):
		for k, v in self.stoi.items():
			self.itos[v] = k
	
	def split_data(self):
		indices = np.random.permutation(len(self.names))
		self.marked_names = [self.marked_names[i] for i in indices]
		limit_1 = int(len(self.names) * 0.8)
		limit_2 = int(len(self.names) * 0.9)
		self.train_names = self.marked_names[:limit_1]
		self.validate_names = self.marked_names[limit_1:limit_2]
		self.test_names= self.marked_names[limit_2:]
	
	def pairing(self):
		for name in self.train_names:
			for x, y in zip(name, name[1:]):
				int_x = self.stoi[x]
				int_y = self.stoi[y]
				self.train_xs.append(int_x)
				self.train_ys.append(int_y)

class Model:
	def __init__(self, pd):
		self.train_xs = np.array(pd.train_xs)
		self.train_ys = np.array(pd.train_ys)
		self.X = []
		self.W = np.random.randn(27, 27) * 0.01
		self.h = []
		self.lr = 0.3
		self.v = np.zeros((27, 27))
		self.beta = 0.9
	
	def softmax(self, z):
		exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
		return exp_z / np.sum(exp_z, axis=1, keepdims=True)
	
	def encode_data(self):
		self.X = np.eye(27)[self.train_xs]
		self.Y = np.eye(27)[self.train_ys]
	
	def train(self):
		for i in range(1001):
			z = self.X @ self.W
			h = self.softmax(z)
			probs = h[np.arange(len(self.train_ys)), self.train_ys]
			loss = -(1 / len(self.Y)) * np.sum(np.log(probs))
			grad = (1 / len(self.Y)) * (self.X.T @ (h - self.Y))
			self.v = self.v * self.beta + grad
			self.W -= self.lr * self.v
			if i % 100 == 0:
				print(f"Epoch: {i} Loss: {loss}")
		print(self.gen_names())
	
	def gen_names(self):
		ix = pd.stoi["."] #0
		name = ""
		while True:
			x = np.eye(27)[[ix]]
			z = x @ self.W
			h = self.softmax(z)
			ix = np.random.choice(27, p=h[0])
			char = pd.itos[ix]
			if char == ".":
				break
			name += char
		return name

np.random.seed(0)
ds = Dataset()
ds.load_names()
pd = ProcessData(ds)
pd.add_mark()
pd.build_stoi()
pd.build_itos()
pd.split_data()
pd.pairing()
model = Model(pd)
model.encode_data()
model.train()