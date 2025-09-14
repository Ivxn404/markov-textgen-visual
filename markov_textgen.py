import sys, random, pickle, argparse, re, collections

class MarkovChain:
    def __init__(self, order=3):
        self.order = order
        self.table = collections.defaultdict(list)
    def train(self, text):
        tokens = re.findall(r"\b\w+\b|[.,!?;]", text, re.UNICODE)
        buf = []
        for token in tokens:
            buf.append(token)
            if len(buf) > self.order:
                buf.pop(0)
            if len(buf) == self.order:
                key = tuple(buf[:-1])
                self.table[key].append(buf[-1])
    def generate(self, length=100, start=None):
        if not self.table:
            raise RuntimeError("No model trained")
        if start is None:
            start = random.choice(list(self.table.keys()))
        result = list(start)
        for _ in range(length):
            key = tuple(result[-(self.order-1):])
            next_words = self.table.get(key)
            if not next_words:
                key = random.choice(list(self.table.keys()))
                next_words = self.table[key]
            word = random.choice(next_words)
            result.append(word)
        return ' '.join(result)
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump((self.order, dict(self.table)), f)
    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            order, table = pickle.load(f)
            mc = MarkovChain(order)
            mc.table = collections.defaultdict(list, table)
            return mc

def visualize_chain(chain, topN=30):
    import networkx as nx
    import matplotlib.pyplot as plt
    # Build graph of most common transitions
    G = nx.DiGraph()
    edge_freq = {}
    for key, values in chain.table.items():
        for v in values:
            edge = (str(key), v)
            edge_freq[edge] = edge_freq.get(edge, 0) + 1
    top_edges = sorted(edge_freq.items(), key=lambda x: x[1], reverse=True)[:topN]
    for (src, dst), w in top_edges:
        G.add_edge(src, dst, weight=w)
    plt.figure(figsize=(12,6))
    pos = nx.spring_layout(G, k=0.7)
    widths = [G[u][v]['weight']/max(1,max(edge_freq.values()))*6 for u,v in G.edges()]
    nx.draw(G, pos, with_labels=True, node_size=550, node_color='skyblue',
            arrowsize=16, edge_color='gray', width=widths, font_size=9)
    plt.title("Markov Chain: Most Frequent Transitions")
    plt.tight_layout()
    plt.show()

def plot_word_hist(text):
    import matplotlib.pyplot as plt
    import collections
    words = text.split()
    counter = collections.Counter(words)
    most_common = counter.most_common(20)
    plt.figure(figsize=(10,4))
    plt.bar([w for w,_ in most_common], [c for _,c in most_common], color="#61c0e6")
    plt.title("Top 20 Generated Words")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def main_markov():
    parser = argparse.ArgumentParser(description="Markov Chain Text Generator")
    parser.add_argument("--train", type=str, help="Text file to train model")
    parser.add_argument("--load", type=str, help="Load model from file")
    parser.add_argument("--save", type=str, help="Save model after training")
    parser.add_argument("--order", type=int, default=3, help="Markov chain order")
    parser.add_argument("--generate", type=int, default=100, help="Words to generate")
    parser.add_argument("--start", type=str, help="Starting string")
    parser.add_argument("--visualize", action="store_true", help="Show network graph visualization")
    parser.add_argument("--hist", action="store_true", help="Show histogram after generating")
    args = parser.parse_args()
    chain = MarkovChain(args.order)
    if args.load:
        chain = MarkovChain.load(args.load)
    if args.train:
        with open(args.train,encoding='utf8') as f:
            text = f.read()
            chain.train(text)
            if args.visualize:
                visualize_chain(chain)
    if args.save:
        chain.save(args.save)
    if args.generate:
        start = tuple(args.start.strip().split()) if args.start else None
        gen = chain.generate(args.generate, start)
        print(gen)
        if args.hist:
            plot_word_hist(gen)

if __name__ == "__main__" and "markov" in sys.argv[0]:
    main_markov()
