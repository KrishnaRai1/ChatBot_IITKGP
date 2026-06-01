import { useState } from 'react';
import { FiCopy, FiCheck } from 'react-icons/fi';

function CopyButton({ value }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch (error) {
      console.error('Copy action failed', error);
    }
  };

  return (
    <button type="button" className={`copy-action ${copied ? 'copied' : ''}`} onClick={handleCopy}>
      {copied ? <FiCheck className="copy-icon" /> : <FiCopy className="copy-icon" />}
      <span>{copied ? 'Copied!' : 'Copy'}</span>
    </button>
  );
}

export default CopyButton;
