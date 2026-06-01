function ChatInput({
  degrees,
  selectedDegree,
  question,
  isLoading,
  onDegreeChange,
  onQuestionChange,
  onSubmit,
}) {
  return (
    <form className="chat-form" onSubmit={onSubmit}>
      <div className="chat-input-grid">
        <label className="field-block">
          <span className="field-label">Degree</span>
          <select value={selectedDegree} onChange={onDegreeChange} required>
            <option value="" disabled>
              Select Degree
            </option>
            {degrees.map(deg => (
              <option key={deg} value={deg}>
                {deg}
              </option>
            ))}
          </select>
        </label>

        <label className="field-block field-grow">
          <span className="field-label">Ask a question</span>
          <input
            type="text"
            value={question}
            onChange={onQuestionChange}
            placeholder="Type your question here..."
            autoComplete="off"
            required
          />
        </label>
      </div>

      <button className="send-btn" type="submit" disabled={isLoading}>
        {isLoading ? 'Generating answer...' : 'Send Question'}
      </button>
    </form>
  );
}

export default ChatInput;
