import { getPdfUrl } from '../utils/pdfMapping';

function SourceCard({ source }) {
  const label = source.display_name || source.collection;
  const pdfUrl = getPdfUrl(source.collection, source.display_name);

  const handleClick = () => {
    if (pdfUrl) {
      window.open(pdfUrl, '_blank', 'noopener,noreferrer');
    }
  };

  return (
    <article
      className={`source-card ${pdfUrl ? 'source-card-clickable' : ''}`}
      onClick={handleClick}
      role={pdfUrl ? 'button' : 'article'}
      tabIndex={pdfUrl ? 0 : -1}
      onKeyPress={pdfUrl ? (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          handleClick();
        }
      } : undefined}
      title={pdfUrl ? `Click to open ${label} PDF` : undefined}
    >
      <div className="source-card-icon" aria-hidden="true">📄</div>
      <div className="source-card-text">
        <h4>{label}</h4>
        <p>Updated: {source.date || 'Unknown'}</p>
      </div>
    </article>
  );
}

export default SourceCard;
