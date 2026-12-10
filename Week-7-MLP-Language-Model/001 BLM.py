import numpy as np

class Dataset:
	def __init__(self):
		self.path = "/storage/emulated/0/DATASETS/shakespeare.txt"
		self.data = ""
	
	def load_data(self):
		with open(self.path, "r", encoding="utf-8") as file:
			self.data = file.read()

class Tokenization:
	def __init__(self, dataset):
		self.data = dataset.data
		self.stoi = {}
		self.itos = {}
		self.tokens = []
		self.training_data = []
		self.validation_data = []
		self.chars = []
	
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
	def __init__(self, tokenization):
		self.training_data = tokenization.training_data
		self.validation_data = tokenization.validation_data
		self.t_X = []
		self.t_Y = []
		self.v_X = []
		self.v_Y = []
		self.chars = tokenization.chars
		self.counts = []
		self.prob_matrix = []
		self.itos = tokenization.itos
	
	def prepare_data(self):
		self.t_X = self.training_data[:-1]
		self.t_Y = self.training_data[1:]
		self.v_X = self.validation_data[:-1]
		self.v_Y = self.validation_data[1:]
		self.counts = np.zeros((len(self.chars), len(self.chars)), dtype=int)
		np.add.at(self.counts, (self.t_X, self.t_Y), 1)
	
	def smoothing(self):
		self.counts += 1
	
	def normalization(self):
		self.prob_matrix = self.counts / np.sum(self.counts, axis=1, keepdims=True)
	
	def calculate_loss(self, x, y):
		total_steps = 0
		total_loss = 0
		for idx in range(len(x)):
			total_steps += 1
			prob = self.prob_matrix[x[idx], y[idx]]
			nll = -np.log(prob)
			total_loss += nll
		loss = total_loss / total_steps
		return loss
	
	def generate_text(self):
		chars = []
		first_char = np.random.choice(len(self.chars))
		for i in range(10000):
			next_char = np.random.choice(len(self.chars), p=self.prob_matrix[first_char])
			first_char = next_char
			current_char = self.itos[next_char]
			chars.append(current_char)
		return "".join(chars)

dataset = Dataset()
dataset.load_data()
tokenization = Tokenization(dataset)
tokenization.build_stoi()
tokenization.build_itos()
tokenization.tton()
tokenization.split_data()
model = Model(tokenization)
model.prepare_data()
model.smoothing()
model.normalization()
text = model.generate_text()
t_X = model.t_X
t_Y = model.t_Y
v_X = model.v_X
v_Y = model.v_Y
print(f"Generated Text: {text}\n")
print(f"Training Loss: {model.calculate_loss(t_X, t_Y)}")
print(f"Validation Loss: {model.calculate_loss(v_X, v_Y)}")