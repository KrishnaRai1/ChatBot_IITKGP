import usePageTitle from '../hooks/usePageTitle';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import newsData from '../data/news.json';
import styles from '../styles/PageLayout.module.css';
import newsStyles from './News.module.css';

const categories = ['All', 'Admission', 'Announcement', 'Award', 'Conference'];
const PAGE_SIZE = 15;

function formatDate(dateStr) {
	return new Date(dateStr).toLocaleDateString('en-IN', {
		day: 'numeric', month: 'short', year: 'numeric'
	});
}

export default function News() {
	usePageTitle('News & Announcements');
	const [activeCategory, setActiveCategory] = useState('All');
	const [page, setPage] = useState(1);
	const [selected, setSelected] = useState(null);

	const filtered = activeCategory === 'All'
		? newsData
		: newsData.filter(n => n.category === activeCategory);

	const totalPages = Math.ceil(filtered.length / PAGE_SIZE);
	const paginated = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

	const handleCategory = (cat) => {
		setActiveCategory(cat);
		setPage(1);
	};

	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>News</span>
						</div>
						<h1 className={styles.pageTitle}>News & Announcements</h1>
						<p className={styles.pageSubtitle}>
							Admission notices, academic announcements, awards, and conference updates from the Academic Section.
						</p>
					</div>
				</div>
			</div>

			<div className="container">
				<div className={newsStyles.filterBar}>
					{categories.map(cat => (
						<button
							key={cat}
							className={`${newsStyles.filterBtn} ${activeCategory === cat ? newsStyles.active : ''}`}
							onClick={() => handleCategory(cat)}
						>
							{cat}
						</button>
					))}
				</div>

				{paginated.length === 0 ? (
					<p className={newsStyles.empty}>No news items found for this category.</p>
				) : (
					<div className={newsStyles.newsList}>
						{paginated.map(item => (
							<div key={item.id} className={newsStyles.newsRow}>
								<span className={newsStyles.date}>{formatDate(item.date)}</span>
								<span className={newsStyles.category}>{item.category}</span>
								<span className={newsStyles.newsTitle}>{item.title}</span>
								<button
									className={newsStyles.readMore}
									onClick={() => setSelected(item)}
								>
									Read more →
								</button>
							</div>
						))}
					</div>
				)}

				{totalPages > 1 && (
					<div className={newsStyles.pagination}>
						<button
							className={newsStyles.pageBtn}
							onClick={() => setPage(p => p - 1)}
							disabled={page === 1}
						>← Prev</button>

						{Array.from({ length: totalPages }, (_, i) => i + 1).map(p => (
							<button
								key={p}
								className={`${newsStyles.pageBtn} ${page === p ? newsStyles.activePage : ''}`}
								onClick={() => setPage(p)}
							>
								{p}
							</button>
						))}

						<button
							className={newsStyles.pageBtn}
							onClick={() => setPage(p => p + 1)}
							disabled={page === totalPages}
						>Next →</button>

						<span className={newsStyles.pageInfo}>
							Page {page} of {totalPages}
						</span>
					</div>
				)}

				<div className={newsStyles.pageBottom} />
			</div>

			{/* Overlay */}
			{selected && (
				<div className={newsStyles.overlay} onClick={() => setSelected(null)}>
					<div className={newsStyles.overlayCard} onClick={e => e.stopPropagation()}>
						<div className={newsStyles.overlayHeader}>
							<span className={newsStyles.overlayCategory}>{selected.category}</span>
							<h2 className={newsStyles.overlayTitle}>{selected.title}</h2>
							<span className={newsStyles.overlayDate}>{formatDate(selected.date)}</span>
							<button
								className={newsStyles.overlayClose}
								onClick={() => setSelected(null)}
								aria-label="Close"
							>×</button>
						</div>
						<div className={newsStyles.overlayBody}>
							<p className={newsStyles.overlayExcerpt}>{selected.excerpt}</p>
						</div>
						<div className={newsStyles.overlayFooter}>
							<a
								href={selected.link}
								target="_blank"
								rel="noreferrer"
								className={newsStyles.fullNewsLink}
							>
								Read Full News →
							</a>
						</div>
					</div>
				</div>
			)}
		</div>
	);
}
