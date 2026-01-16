import re
from collections import defaultdict


def get_vocab(data):
    """create initial vocabulary from tokenized words."""
    vocab = defaultdict(int)
    # data is already a list of tokenized words like "l o w </w>"
    for word in data:
        vocab[word] += 1
    return vocab


def get_stats(vocab):
    """count frequency of all adjacent symbol pairs in vocabulary."""
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs


def merge_vocab(best_pair, vocab_in):
    """merge all occurrences of best_pair in vocabulary."""
    vocab_out = defaultdict(int)
    bigram = re.escape(' '.join(best_pair))
    # match exact pair as sequence of space-separated tokens
    p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')

    for word in vocab_in:
        # replace pair with merged symbol
        merged_word = p.sub(''.join(best_pair), word)
        vocab_out[merged_word] = vocab_in[word]
    return vocab_out


def learn_bpe(data, num_merges):
    """
    train bpe model.

    args:
        data: list of strings (training corpus)
        num_merges: number of merge operations

    returns:
        tuple: (final vocabulary, list of merges)
    """
    # tokenize: space-separate characters, add end-of-word marker
    tokenized_data = [' '.join(word) + ' </w>' for line in data for word in line.strip().split()]
    vocab = get_vocab(tokenized_data)
    merges = []

    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        # find most frequent pair
        best_pair = max(pairs, key=pairs.get)
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)
        if (i + 1) % 100 == 0:  # print every 100th merge to reduce output
            print(f"merge {i+1}: {best_pair} -> {''.join(best_pair)}")

    return vocab, merges


def encode(text, merges):
    """
    encode text using learned bpe merges.

    args:
        text: input string to tokenize
        merges: list of learned merge rules

    returns:
        list of tokens
    """
    # tokenize same way as training data
    tokens = [' '.join(word) + ' </w>' for word in text.split()]

    # apply each merge in order
    for merge in merges:
        for i in range(len(tokens)):
            bigram = re.escape(' '.join(merge))
            p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
            tokens[i] = p.sub(''.join(merge), tokens[i])

    return tokens


def main():
    # load shakespeare corpus
    with open('shakespeare.txt', 'r', encoding='utf-8') as f:
        corpus = f.readlines()

    # train with 1000 merges
    print("training bpe with 1000 merges...")
    final_vocab, learned_merges = learn_bpe(corpus, num_merges=1000)

    print(f"\nfinal vocabulary size: {len(final_vocab)}")

    # deliverable (a): show learned merge rules
    print("\n" + "="*50)
    print("learned merge rules:")
    print("="*50)
    for i, merge in enumerate(learned_merges[:20]):  # show first 20
        print(f"{i+1}. {merge} -> {''.join(merge)}")
    print(f"... ({len(learned_merges) - 20} more merges)")
    print(f"\nlast 10 merges:")
    for i, merge in enumerate(learned_merges[-10:], start=len(learned_merges)-9):
        print(f"{i}. {merge} -> {''.join(merge)}")

    # deliverable (b): encode yorick string
    print("\n" + "="*50)
    print("encoding test string:")
    print("="*50)
    sample_string = "Alas, poor Yorick! I knew him, Horatio:"
    print(f"input: {sample_string}")
    encoded = encode(sample_string, learned_merges)
    print(f"tokens: {encoded}")
    print(f"number of tokens: {len(encoded)}")


if __name__ == "__main__":
    main()
