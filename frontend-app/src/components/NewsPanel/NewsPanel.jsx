import { Link } from 'react-router-dom';
import newsData from '../../data/news.json';
import styles from './NewsPanel.module.css';

function formatDate(dateStr) {
	return new Date(dateStr).toLocaleDateString('en-IN', {
		day: 'numeric', month: 'short', year: 'numeric'
	});
}

export default function NewsPanel({ limit = 4 }) {
	const items = newsData.slice(0, limit);

	return (
		<div className={styles.panel}>
			<div className={styles.panelHeader}>
				<span className={styles.panelTitle}>Latest News</span>
			</div>
			<ul className={styles.newsList}>
				{items.map(item => (
					<li key={item.id} className={styles.newsItem}>
						<div className={styles.newsMeta}>
							<span className={styles.newsCategory}>{item.category}</span>
							<span className={styles.newsDate}>{formatDate(item.date)}</span>
						</div>
						<div className={styles.newsTitle}>{item.title}</div>
					</li>
				))}
			</ul>
			<div className={styles.panelFooter}>
				<Link to="/news" className={styles.seeAllLink}>View all news →</Link>
			</div>
		</div>
	);
}
