import NewsPanel from '../NewsPanel/NewsPanel';
import styles from './QuoteBar.module.css';

const quotes = [
	{ text: "The roots of education are bitter, but the fruit is sweet.", author: "Aristotle" },
	{ text: "Education is the most powerful weapon which you can use to change the world.", author: "Nelson Mandela" },
	{ text: "An investment in knowledge pays the best interest.", author: "Benjamin Franklin" },
	{ text: "The beautiful thing about learning is that no one can take it away from you.", author: "B.B. King" },
];

export default function QuoteBar({ quoteIndex = 0 }) {
	const quote = quotes[quoteIndex % quotes.length];

	return (
		<section className={styles.quoteBar}>
			<div className={`container ${styles.inner}`}>
				<div className={styles.quoteSection}>
					<div className={styles.accent} />
					<blockquote className={styles.quoteText}>"{quote.text}"</blockquote>
					<p className={styles.quoteAuthor}>— {quote.author}</p>
				</div>
				<NewsPanel limit={4} />
			</div>
		</section>
	);
}
