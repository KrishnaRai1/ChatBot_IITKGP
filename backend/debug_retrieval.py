import sys
sys.path.append('.')
from rag_bridge_improved import retrieve_from_collections, find_matching_collections, ask
import json

print("=== TEST 1: Direct retrieval for credit query ===")
collections = find_matching_collections('UG')
q = 'what is the credit requirement to get degree'
print(f'Query: {q}')
print(f'\nRetrieving...')
results = retrieve_from_collections(q, collections, k=3)

print(f'Got {len(results)} results:')
for i, r in enumerate(results):
    text_preview = r['text'][:100].replace('\n', ' ')
    print(f'{i+1}. Score={r["weighted_score"]:.3f}: {text_preview}...')

print("\n=== TEST 2: Full conversation with credit question ===")
answer, sources = ask('UG', 'what is the credit requirement to get degree', [])
print(f"Answer length: {len(answer)} chars")
print(f"First 200 chars: {answer[:200]}")
print(f"Sources: {len(sources)}")
if sources:
    print(f"First source text (first 100): {sources[0]['text'][:100]}")

print("\n=== TEST 3: Follow-up question about fulfillment ===")
history = [
    {'role': 'user', 'content': 'what is the credit requirement to get degree'},
    {'role': 'assistant', 'content': answer}
]
answer2, sources2 = ask('UG', 'what if I not able to fulfill it', history)
print(f"Follow-up answer length: {len(answer2)} chars")
print(f"Follow-up first 200 chars: {answer2[:200]}")
print(f"Follow-up sources: {len(sources2)}")

