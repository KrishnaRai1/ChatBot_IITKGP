import React from 'react';
import CopyButton from './CopyButton';
import MarkdownRenderer from './MarkdownRenderer';
import SourceCard from './SourceCard';

function ChatMessage({ message }) {
  const isUser = message.role === 'user';

  return (
    <div className={`chat-message ${isUser ? 'chat-message-user' : 'chat-message-assistant'}`}>
      <div className={`message-bubble ${isUser ? 'bubble-user' : 'bubble-assistant'}`}>
        <div className="message-toprow">
          <span className={`message-label ${isUser ? 'message-label-user' : 'message-label-assistant'}`}>
            {isUser ? 'You' : 'Assistant'}
          </span>
          {!isUser && <CopyButton value={message.content} />}
        </div>

        {isUser ? (
          <p className="message-text">{message.content}</p>
        ) : (
          <MarkdownRenderer>{message.content}</MarkdownRenderer>
        )}
      </div>

      {!isUser && message.sources?.length > 0 && (
        <div className="source-panel">
          <div className="source-panel-title">Sources Used</div>
          <div className="source-grid">
            {message.sources.map((source, index) => (
              <SourceCard key={`${source.collection}-${index}`} source={source} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default ChatMessage;
