import { useEffect } from 'react';

const SITE_NAME = 'Academic Section, IIT Kharagpur';

export default function usePageTitle(pageTitle) {
	useEffect(() => {
		document.title = pageTitle
			? `${pageTitle} | ${SITE_NAME}`
			: SITE_NAME;
	}, [pageTitle]);
}
