// components/ScrollToTop.jsx
import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';

export default function ScrollToTop() {
	const { pathname, hash } = useLocation();

	useEffect(() => {
		if (hash) {
			const element = document.getElementById(hash.slice(1));

			if (element) {
				element.scrollIntoView({ behavior: 'smooth' });
			}
		} else {
			window.scrollTo({
				top: 0,
				left: 0,
				behavior: 'auto'
			});
		}
	}, [pathname, hash]);

	return null;
}