import NewsPanel from '../NewsPanel/NewsPanel';
import Carousel from '../Carousel/Carousel';
//import carouselData from '../../data/carousel.json';
import styles from './Hero.module.css';

export default function Hero() {
	const carouselData = [
        { id: 1, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1775560266_4d3a4ed401629bcf5787.jpeg"},
        { id: 2, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1776770399_9a11694a31515470945e.jpeg"},
        { id: 3, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1773660961_822afcdd17628387fcf6.jpeg"},
        { id: 4, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1775293653_38f54693219493982d35.png" },
        { id: 5, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1776397225_be2a10d28d92b7640f6b.png" },
        { id: 6, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1775709234_741ea9cf039b71fb2ef3.png" },
        { id: 7, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1777027250_6ccaed0425004867479a.jpg" },
        { id: 8, src: "https://www.iitkgp.ac.in/assets/uploads/banners/1772020867_04228f4ab12e7f9d6210.png" }
    ];
	return (
		<div className={styles['container']}>
			<div className={styles['carousel-container']}>
				<Carousel data={carouselData}/>
			</div>
			<NewsPanel limit={4} />
		</div>
	);
}
