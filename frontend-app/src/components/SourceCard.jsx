function SourceCard({ source }) {
  const label = source.display_name || source.collection;

  return (
    <article className="source-card">
      <div className="source-card-icon" aria-hidden="true">📄</div>
      <div className="source-card-text">
        <h4>{label}</h4>
        <p>Updated: {source.date || 'Unknown'}</p>
      </div>
    </article>
  );
}

export default SourceCard;
