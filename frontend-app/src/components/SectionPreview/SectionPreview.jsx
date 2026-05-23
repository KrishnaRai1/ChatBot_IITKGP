import { Link } from 'react-router-dom';
import styles from './SectionPreview.module.css';

export default function SectionPreview({
	title,
	description,
	subItems = [],
	ctaLabel = 'Know More',
	ctaPath = '/',
}) {
	return (
		<section className={styles.section}>
			<div className="container">
				<div className={styles.content}>
					<h2 className={styles.title}>{title}</h2>
					<div className={styles.divider} />
					<p className={styles.description}>{description}</p>
					{subItems.length > 0 && (
						<div className={styles.subItems}>
							{subItems.map(item => (
								<span key={item} className={styles.subItem}>{item}</span>
							))}
						</div>
					)}
					<Link to={ctaPath} className={styles.cta}>{ctaLabel} →</Link>
				</div>
			</div>
		</section>
	);
}
