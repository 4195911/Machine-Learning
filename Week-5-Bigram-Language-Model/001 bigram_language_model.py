import numpy as np

class Dataset:
	def __init__(self):
		self.path = "/storage/emulated/0/DATASETS/names.txt"
		self.names = []
		
	def load_names(self):
		with open(self.path, "r", encoding="utf-8") as file:
			self.names = file.read().splitlines()

class ProcessData:
	def __init__(self, dataset):
		self.names = dataset.names
		self.marked_names = []
		self.stoi = {}
		self.itos = {}
		self.train_names = []
		self.validate_names = []
		self.test_names = []
	
	def add_marker(self):
		for name in self.names:
			name = "." + name + "."
			self.marked_names.append(name)
	
	def string_to_idx(self):
		chars = sorted(set("".join(self.marked_names)))
		for k, v in enumerate(chars):
			self.stoi[v] = k
	
	def idx_to_string(self):
		for k, v in self.stoi.items():
			self.itos[v] = k
	
	def split_data(self):
		indices = np.random.permutation(len(self.marked_names))
		limit_1 = int(len(self.marked_names) * 0.8)
		limit_2 = int(len(self.marked_names) * 0.9)
		self.marked_names = [self.marked_names[i] for i in indices]
		self.train_names = self.marked_names[:limit_1]
		self.validate_names = self.marked_names[limit_1:limit_2]
		self.test_names = self.marked_names[limit_2:]

class BigramModel:
	def __init__(self, process):
		self.stoi = process.stoi
		self.itos = process.itos
		self.train_names = process.train_names
		self.validate_names = process.validate_names
		self.test_names = process.test_names
		self.train_X = []
		self.train_prob = []
	
	def train(self):
		self.train_X = np.zeros((27, 27), dtype=int)
		self.train_X += 1
		for name in self.train_names:
			for a, b in zip(name, name[1:]):
				int_a = self.stoi[a]
				int_b = self.stoi[b]
				self.train_X[int_a, int_b] += 1
	
	def create_train_prob(self):
		self.train_prob = self.train_X / self.train_X.sum(axis=1, keepdims=True)
	
	def loss(self, names):
		total_loss = 0
		total_steps = 0
		for name in names:
			for a, b in zip(name, name[1:]):
				total_steps += 1
				int_a = self.stoi[a]
				int_b = self.stoi[b]
				prob = self.train_prob[int_a][int_b]
				nll = -np.log(prob)
				total_loss += nll
		return total_loss / total_steps

np.random.seed(0)
dataset = Dataset()
dataset.load_names()
process = ProcessData(dataset)
process.add_marker()
process.string_to_idx()
process.idx_to_string()
process.split_data()
bigram = BigramModel(process)
bigram.train()
bigram.create_train_prob()
print("Training Loss: ", bigram.loss(bigram.train_names))
print("Validation Loss: ", bigram.loss(bigram.validate_names))
print("Test Loss: ", bigram.loss(bigram.test_names))