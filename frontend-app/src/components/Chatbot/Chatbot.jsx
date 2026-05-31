import React, { useState, useEffect, useRef } from 'react';
import styles from './Chatbot.module.css'

const API_BASE = 'http://127.0.0.1:8000';

function Chatbot() {
    const [isOpen, setIsOpen] = useState(false);
    const [degrees, setDegrees] = useState([]);
    const [selectedDegree, setSelectedDegree] = useState('');
    const [question, setQuestion] = useState('');
    const [messages, setMessages] = useState([
        { role: 'bot', text: 'Hello! How can I help you today? Please select your degree and ask your question.' }
    ]);
    const [isLoading, setIsLoading] = useState(false);
    const messagesEndRef = useRef(null);

    useEffect(() => {
        // Fetch degrees on mount
        fetch(`${API_BASE}/degrees`)
            .then(res => res.json())
            .then(data => {
                if (data.degrees) setDegrees(data.degrees);
            })
            .catch(err => console.error('Failed to load degrees:', err));
    }, []);

    useEffect(() => {
        // Scroll to bottom when messages change
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [messages, isLoading]);

    const toggleChat = () => setIsOpen(!isOpen);

    const handleSubmit = async (e) => {
        e.preventDefault();
        if (!selectedDegree || !question.trim()) return;

        const userQ = question.trim();
        setMessages(prev => [...prev, { role: 'user', text: userQ }]);
        setQuestion('');
        setIsLoading(true);

        try {
            const res = await fetch(`${API_BASE}/query`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ degree: selectedDegree, question: userQ })
            });

            if (!res.ok) {
                const errorData = await res.json();
                setMessages(prev => [...prev, { role: 'bot', text: errorData.detail || 'Error communicating with backend.' }]);
            } else {
                const data = await res.json();
                setMessages(prev => [...prev, { role: 'bot', text: data.answer, sources: data.sources }]);
            }
        } catch (err) {
            console.error(err);
            setMessages(prev => [...prev, { role: 'bot', text: 'Unable to reach the server. Please check if the backend is running.' }]);
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className={styles['chatbot-widget']}>
            <div className={`${styles['chat-window']} ${isOpen ? '' : styles.hidden}`}>
                <div className={styles['chat-header']}>
                    <h4>Ask Academic Section</h4>
                    <button onClick={toggleChat} className={styles['close-chat']} aria-label="Close chat">×</button>
                </div>
                <div className={styles['chat-messages']}>
                    {messages.map((msg, idx) => (
                        <div key={idx} className={`${styles.msg} ${msg.role === 'user' ? styles['user-msg'] : styles['bot-msg']}`}>
                            <span dangerouslySetInnerHTML={{ __html: msg.text.replace(/\n/g, '<br/>') }} />
                            {msg.sources && msg.sources.map((s, i) => (
                                <span key={i} className={styles['source-link']}>[{i + 1}] {s.collection} ({s.date})</span>
                            ))}
                        </div>
                    ))}
                    {isLoading && <div className={styles['loading-indicator']}>Thinking...</div>}
                    <div ref={messagesEndRef} />
                </div>
                <form className={styles['chat-form']} onSubmit={handleSubmit}>
                    <select
                        className={styles['degree-select']}
                        required
                        value={selectedDegree}
                        onChange={e => setSelectedDegree(e.target.value)}
                    >
                        <option value="" disabled>Select Degree</option>
                        {degrees.map(deg => (
                            <option key={deg} value={deg}>{deg}</option>
                        ))}
                    </select>
                    <div className={styles['input-row']}>
                        <input
                            type="text"
                            className={styles['chat-input']}
                            placeholder="Type your question..."
                            required
                            autoComplete="off"
                            value={question}
                            onChange={e => setQuestion(e.target.value)}
                        />
                        <button type="submit" className={styles['send-btn']} disabled={isLoading}>
                            <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor">
                                <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"></path>
                            </svg>
                        </button>
                    </div>
                </form>
            </div>
            <button onClick={toggleChat} className={styles['chat-toggle']} style={{display: isOpen ? 'none': 'flex'}} aria-label="Open chat">
                <svg fill="currentColor" viewBox="0 0 20 20" width="24" height="24">
                    <path d="M18 10c0 3.866-3.582 7-8 7a8.841 8.841 0 01-4.083-.98L2 17l1.338-3.123C2.493 12.767 2 11.434 2 10c0-3.866 3.582-7 8-7s8 3.134 8 7zM7 9H5v2h2V9zm8 0h-2v2h2V9zM9 9h2v2H9V9z"></path>
                </svg>
            </button>
        </div>
    );
}

export default Chatbot;
