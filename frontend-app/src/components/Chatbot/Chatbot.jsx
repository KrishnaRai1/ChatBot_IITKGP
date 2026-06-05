import React, { useState, useEffect, useRef } from 'react';
import ChatMessage from '../ChatMessage';
import ChatInput from '../ChatInput';
import styles from './Chatbot.module.css';

const API_BASE = 'http://127.0.0.1:8000';

function Chatbot() {
  const [isOpen, setIsOpen] = useState(false);
  const [degrees, setDegrees] = useState([]);
  const [selectedDegree, setSelectedDegree] = useState('');
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState([
    {
      role: 'bot',
      content:
        'Hello! Please select your degree, ask your regulation question, and I will return a clean answer with cited source cards.',
    },
  ]);
  const [isLoading, setIsLoading] = useState(false);
  const [configId, setConfigId] = useState('default');
  const messagesEndRef = useRef(null);

  useEffect(() => {
    fetch(`${API_BASE}/degrees`)
      .then(res => res.json())
      .then(data => {
        if (data.degrees) setDegrees(data.degrees);
        if (data.config_id) setConfigId(data.config_id);
      })
      .catch(err => console.error('Failed to load degrees:', err));
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [messages]);

  const toggleChat = () => setIsOpen(prev => !prev);

  const handleSubmit = async event => {
    event.preventDefault();
    if (!selectedDegree || !question.trim()) return;

    const userText = question.trim();
    const userMessage = { role: 'user', content: userText, createdAt: new Date().toISOString() };
    const placeholderMessage = {
      role: 'bot',
      content: 'Gathering the best answer from the regulations...',
      pending: true,
      createdAt: new Date().toISOString(),
    };

    const updatedMessages = [...messages, userMessage, placeholderMessage];
    setMessages(updatedMessages);
    setQuestion('');
    setIsLoading(true);

    // Build history from non-pending messages only
    const history = updatedMessages
      .filter(msg => msg.role === 'user' || (msg.role === 'bot' && !msg.pending))
      .map(msg => ({ role: msg.role === 'user' ? 'user' : 'assistant', content: msg.content }));

    const placeholderIndex = updatedMessages.length - 1;

    try {
      const response = await fetch(`${API_BASE}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          degree: selectedDegree,
          question: userText,
          history,
          config_id: configId,
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Error communicating with backend.');
      }

      const data = await response.json();
      setMessages(prev =>
        prev.map((msg, idx) =>
          idx === placeholderIndex
            ? { ...msg, content: data.answer, sources: data.sources, pending: false }
            : msg
        )
      );
    } catch (error) {
      console.error(error);
      setMessages(prev =>
        prev.map((msg, idx) =>
          idx === placeholderIndex
            ? {
                ...msg,
                content: error.message || 'Unable to reach the server. Please check the backend.',
                pending: false,
              }
            : msg
        )
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className={styles['chatbot-widget']}>
      <div className={`${styles['chat-window']} ${isOpen ? '' : styles.hidden}`}>
        <div className={styles['chat-header']}>
          <div>
            <h4>IIT KGP Regulations Assistant</h4>
            <p>Select a degree and ask a question to get answers with sources.</p>
          </div>
          <button onClick={toggleChat} className={styles['close-chat']} aria-label="Close chat">
            ×
          </button>
        </div>

        <div className={styles['chat-messages']}>
          {messages.map((msg, idx) => (
            <ChatMessage key={`${msg.role}-${idx}-${msg.createdAt || idx}`} message={msg} />
          ))}
          {isLoading && <div className={styles['loading-indicator']}>Thinking...</div>}
          <div ref={messagesEndRef} />
        </div>

        <ChatInput
          degrees={degrees}
          selectedDegree={selectedDegree}
          question={question}
          isLoading={isLoading}
          onDegreeChange={e => setSelectedDegree(e.target.value)}
          onQuestionChange={e => setQuestion(e.target.value)}
          onSubmit={handleSubmit}
        />
      </div>

      <button onClick={toggleChat} className={styles['chat-toggle']} aria-label="Open chat">
        <svg fill="currentColor" viewBox="0 0 20 20" width="24" height="24">
          <path d="M18 10c0 3.866-3.582 7-8 7a8.841 8.841 0 01-4.083-.98L2 17l1.338-3.123C2.493 12.767 2 11.434 2 10c0-3.866 3.582-7 8-7s8 3.134 8 7zM7 9H5v2h2V9zm8 0h-2v2h2V9zM9 9h2v2H9V9z" />
        </svg>
      </button>
    </div>
  );
}

export default Chatbot;
