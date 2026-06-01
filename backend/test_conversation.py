import sys
sys.path.append('.')
from rag_bridge_improved import ask

print("=== TESTING CONVERSATION FLOW ===")

# Test the conversation that was failing
history = []

print("\n1. Attendance question:")
answer1, sources1 = ask('UG', 'what is the attendance requirement', history)
history.extend([
    {'role': 'user', 'content': 'what is the attendance requirement'},
    {'role': 'assistant', 'content': answer1}
])
print(f"Answer: {answer1[:100]}...")
print(f"Sources: {len(sources1)}")

print("\n2. Attendance follow-up:")
answer2, sources2 = ask('UG', 'what if i am not able to fulfill it ?', history)
history.extend([
    {'role': 'user', 'content': 'what if i am not able to fulfill it ?'},
    {'role': 'assistant', 'content': answer2}
])
print(f"Answer: {answer2[:100]}...")
print(f"Sources: {len(sources2)}")

print("\n3. Credit question (should be NEW conversation):")
answer3, sources3 = ask('UG', 'what is the credit to get the degree', history)
history.extend([
    {'role': 'user', 'content': 'what is the credit to get the degree'},
    {'role': 'assistant', 'content': answer3}
])
print(f"Answer: {answer3[:100]}...")
print(f"Sources: {len(sources3)}")

print("\n4. Credit follow-up:")
answer4, sources4 = ask('UG', 'what if i am not able to fulfill it ?', history)
print(f"Answer: {answer4[:100]}...")
print(f"Sources: {len(sources4)}")

print("\n=== CHECKING FOR CREDIT TABLE ===")
for i, source in enumerate(sources3):
    if 'credit' in source['text'].lower() and ('173' in source['text'] or '216' in source['text']):
        print(f"✓ Found credit table in source {i+1}")
        print(f"Text: {source['text'][:200]}...")
        break
else:
    print("✗ Credit table NOT found in sources")