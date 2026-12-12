
from memory import (
    init_db,
    create_conversation,
    save_message,
    get_messages,
    get_conversations
)

# 1. Initialize database
init_db()

print("Database initialized successfully!")

# 2. Create conversation
chat_id = create_conversation("NEXUS Memory Test")

print("Conversation ID:", chat_id)

# 3. Save user message
save_message(
    chat_id,
    "user",
    "My name is Mohamed"
)

# 4. Save AI response
save_message(
    chat_id,
    "assistant",
    "Nice to meet you Mohamed!"
)

print("\nMessages saved successfully!")

# 5. Retrieve messages
messages = get_messages(chat_id)

print("\nConversation History:")

for role, content in messages:
    print(f"{role}: {content}")

# 6. Retrieve all conversations
conversations = get_conversations()

print("\nAll Conversations:")

for conversation in conversations:
    print(conversation)

# 7. Verify results
assert len(messages) == 2
assert messages[0][0] == "user"
assert messages[1][0] == "assistant"

print("\nALL TESTS PASSED!")
