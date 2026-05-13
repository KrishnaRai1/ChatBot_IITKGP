import usePageTitle from '../hooks/usePageTitle';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import faqData from '../data/faq.json';
import styles from '../styles/PageLayout.module.css';
import faqStyles from './FAQ.module.css';

const allCategories = ['All', ...new Set(faqData.map(f => f.category))];

export default function FAQ() {
	usePageTitle('FAQ');
	const [activeCategory, setActiveCategory] = useState('All');
	const [openId, setOpenId] = useState(null);

	const filtered = activeCategory === 'All'
		? faqData
		: faqData.filter(f => f.category === activeCategory);

	return (
		<div>
			<div className={styles.pageHero}>
				<div className={styles.pageHeroPattern} />
				<div className="container">
					<div className={styles.pageHeroContent}>
						<div className={styles.breadcrumb}>
							<Link to="/">Home</Link>
							<span>›</span>
							<span>FAQ</span>
						</div>
						<h1 className={styles.pageTitle}>Frequently Asked Questions</h1>
						<p className={styles.pageSubtitle}>
							Quick answers to the most common academic queries. Can't find what you need? <Link to="/contact" style={{ color: 'var(--secondary-light)' }}>Contact us.</Link>
						</p>
					</div>
				</div>
			</div>

			<div className="container">
				<div className={faqStyles.filterBar}>
					{allCategories.map(cat => (
						<button
							key={cat}
							className={`${faqStyles.filterBtn} ${activeCategory === cat ? faqStyles.active : ''}`}
							onClick={() => setActiveCategory(cat)}
						>
							{cat}
						</button>
					))}
				</div>

				<div className={faqStyles.faqList}>
					{filtered.map(item => (
						<div key={item.id} className={faqStyles.faqItem}>
							<button
								className={faqStyles.faqQuestion}
								onClick={() => setOpenId(openId === item.id ? null : item.id)}
								aria-expanded={openId === item.id}
							>
								<span className={faqStyles.questionText}>{item.question}</span>
								<span className={`${faqStyles.chevron} ${openId === item.id ? faqStyles.open : ''}`}>›</span>
							</button>
							{openId === item.id && (
								<div className={faqStyles.faqAnswer}>
									<span className={faqStyles.answerCategory}>{item.category}</span>
									<p>{item.answer}</p>
								</div>
							)}
						</div>
					))}
				</div>
			</div>
		</div>
	);
}
