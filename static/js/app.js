document.addEventListener('DOMContentLoaded', () => {
    // 1. Tab Navigation
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.dataset.tab;
            
            // Toggle active button
            tabBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            // Toggle active content
            tabContents.forEach(content => {
                content.classList.remove('active');
                if (content.id === `${tabId}-tab`) {
                    content.classList.add('active');
                }
            });
            
            // Clear current results on tab change
            clearResults();
        });
    });

    // 2. Movie Data & Autocomplete Setup
    let movies = [];
    const searchInputs = document.querySelectorAll('.movie-search');
    
    // Fetch all movies from the API to initialize autocompletes
    fetch('/api/movies')
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                movies = data.movies;
            }
        })
        .catch(err => console.error('Error fetching movies:', err));

    searchInputs.forEach(input => {
        const suggestionBox = input.nextElementSibling;
        
        input.addEventListener('input', (e) => {
            const query = e.target.value.toLowerCase().strip();
            if (query.length < 2) {
                suggestionBox.style.display = 'none';
                return;
            }
            
            // Filter movies matching the query
            const matches = movies.filter(m => 
                m.title.toLowerCase().includes(query) || 
                m.genres.toLowerCase().includes(query)
            ).slice(0, 8); // limit to 8 suggestions
            
            if (matches.length === 0) {
                suggestionBox.innerHTML = '<div class="suggestion-item">No movies found</div>';
                suggestionBox.style.display = 'block';
                return;
            }
            
            suggestionBox.innerHTML = '';
            matches.forEach(m => {
                const item = document.createElement('div');
                item.className = 'suggestion-item';
                item.innerHTML = `
                    <div class="suggestion-title">${m.title}</div>
                    <div class="suggestion-genre">${m.genres.split('|').join(' • ')}</div>
                `;
                
                item.addEventListener('click', () => {
                    input.value = m.title;
                    suggestionBox.style.display = 'none';
                });
                
                suggestionBox.appendChild(item);
            });
            
            suggestionBox.style.display = 'block';
        });

        // Hide suggestions when clicking outside
        document.addEventListener('click', (e) => {
            if (e.target !== input && e.target !== suggestionBox) {
                suggestionBox.style.display = 'none';
            }
        });
    });

    // Helper functions to clear/show loading
    const resultsContainer = document.getElementById('results-container');
    const loadingBox = document.querySelector('.loading-box');
    const emptyState = document.querySelector('.empty-state');
    
    function showLoading() {
        resultsContainer.innerHTML = '';
        emptyState.style.display = 'none';
        loadingBox.style.display = 'block';
    }
    
    function hideLoading() {
        loadingBox.style.display = 'none';
    }
    
    function clearResults() {
        resultsContainer.innerHTML = '';
        emptyState.style.display = 'block';
        loadingBox.style.display = 'none';
    }

    // Render results
    function renderRecommendations(title, subtitle, recommendations, scoreType) {
        let scoreLabel = 'Match Score';
        if (scoreType === 'similarity') scoreLabel = 'Similarity Cosine';
        if (scoreType === 'rating') scoreLabel = 'Predicted Rating';
        if (scoreType === 'score') scoreLabel = 'Weighted Score';
        
        let html = `
            <div class="results-header">
                <h3>${title}</h3>
                <p>${subtitle}</p>
            </div>
            <div class="recommendations-list">
        `;
        
        recommendations.forEach((rec, index) => {
            const genresHTML = rec.genres.split('|')
                .map(g => `<span class="genre-tag">${g}</span>`)
                .join('');
                
            let scoreVal = rec.score;
            let displayScore = rec.score;
            if (scoreType === 'rating') {
                displayScore = `${rec.score} / 5.0`;
            }
            
            html += `
                <div class="movie-card">
                    <div class="movie-rank">#${index + 1}</div>
                    <div class="movie-details">
                        <div class="movie-title">${rec.title}</div>
                        <div class="movie-genres">${genresHTML}</div>
                    </div>
                    <div class="movie-score-box">
                        <div class="score-value">${displayScore}</div>
                        <div class="score-label">${scoreLabel}</div>
                    </div>
                </div>
            `;
        });
        
        html += '</div>';
        resultsContainer.innerHTML = html;
    }
    
    function renderError(message) {
        resultsContainer.innerHTML = `
            <div style="text-align: center; padding: 3rem 1.5rem; color: #f87171; border: 1px solid rgba(248, 113, 113, 0.1); background: rgba(248, 113, 113, 0.02); border-radius: 14px;">
                <i class="fas fa-exclamation-triangle" style="font-size: 2rem; margin-bottom: 0.75rem;"></i>
                <p style="font-weight: 500;">Recommendation Failed</p>
                <p style="font-size: 0.85rem; color: #ef4444; margin-top: 0.25rem;">${message}</p>
            </div>
        `;
    }

    // 3. Content-Based Form Submission
    document.getElementById('content-form').addEventListener('submit', (e) => {
        e.preventDefault();
        const movie = document.getElementById('content-movie').value.trim();
        const method = document.getElementById('content-method').value;
        
        if (!movie) return;
        
        showLoading();
        fetch(`/api/recommend/content?movie=${encodeURIComponent(movie)}&method=${method}`)
            .then(res => res.json())
            .then(data => {
                hideLoading();
                if (data.success) {
                    const info = data.data;
                    renderRecommendations(
                        `Similar to "${info.query_movie}"`,
                        `Generated using Content-Based Filtering with ${info.method} analysis of genres, descriptions, and keywords.`,
                        info.recommendations,
                        'similarity'
                    );
                } else {
                    renderError(data.error);
                }
            })
            .catch(err => {
                hideLoading();
                renderError("Network error or server unavailable.");
            });
    });

    // 4. Collaborative Item-KNN Form Submission
    document.getElementById('item-collab-form').addEventListener('submit', (e) => {
        e.preventDefault();
        const movie = document.getElementById('item-collab-movie').value.trim();
        
        if (!movie) return;
        
        showLoading();
        fetch(`/api/recommend/item-collaborative?movie=${encodeURIComponent(movie)}`)
            .then(res => res.json())
            .then(data => {
                hideLoading();
                if (data.success) {
                    const info = data.data;
                    renderRecommendations(
                        `Frequently Rated with "${info.query_movie}"`,
                        `Generated using Item-Based Collaborative Filtering (KNN) reflecting rating behavior correlations.`,
                        info.recommendations,
                        'similarity'
                    );
                } else {
                    renderError(data.error);
                }
            })
            .catch(err => {
                hideLoading();
                renderError("Network error or server unavailable.");
            });
    });

    // 5. Collaborative User-Based Form Submission
    const userIdSelect = document.getElementById('user-collab-id');
    const userTasteDesc = document.getElementById('user-taste-desc');
    
    // Profiles taste description mapping
    const tasteProfiles = {
        1: "Sci-Fi & Action Enthusiast (User likes high-tech plots, space exploration, and action blockbusters. Rates Sci-Fi high, Romance low.)",
        2: "Romance & Drama Lover (User enjoys emotional narratives, love stories, and character-driven plots. Rates Romance high, Sci-Fi low.)",
        3: "Animation & Family Fan (User loves cartoons, Pixar films, Disney classics, and comedies. Rates Family high, Thrillers low.)",
        4: "Crime & Thriller Buff (User prefers suspense, detective profiles, mafia stories, and mind-bending plots. Rates Crime high, Animation low.)",
        0: "General Cinephile (User enjoys a wide, balanced range of movies across all genres without clear bias.)"
    };

    function updateTasteProfile(uid) {
        const profileId = uid % 5;
        userTasteDesc.textContent = tasteProfiles[profileId];
    }
    
    // Initial profile load
    updateTasteProfile(userIdSelect.value);
    
    userIdSelect.addEventListener('change', (e) => {
        updateTasteProfile(e.target.value);
    });
    
    document.getElementById('user-collab-form').addEventListener('submit', (e) => {
        e.preventDefault();
        const userId = userIdSelect.value;
        const method = document.getElementById('user-collab-method').value;
        
        if (!userId) return;
        
        showLoading();
        fetch(`/api/recommend/user-collaborative?userId=${userId}&method=${method}`)
            .then(res => res.json())
            .then(data => {
                hideLoading();
                if (data.success) {
                    const info = data.data;
                    const algoName = method === 'svd' ? 'Matrix Factorization (SVD)' : 'User-Based KNN';
                    renderRecommendations(
                        `Recommendations for User #${info.query_user}`,
                        `Generated using Collaborative Filtering via ${algoName} based on predicted rating values for unrated movies.`,
                        info.recommendations,
                        'rating'
                    );
                } else {
                    renderError(data.error);
                }
            })
            .catch(err => {
                hideLoading();
                renderError("Network error or server unavailable.");
            });
    });

    // 6. Genre Cold Start Submission
    document.getElementById('genre-form').addEventListener('submit', (e) => {
        e.preventDefault();
        const genre = document.getElementById('genre-name').value;
        
        if (!genre) return;
        
        showLoading();
        fetch(`/api/recommend/genre?genre=${encodeURIComponent(genre)}`)
            .then(res => res.json())
            .then(data => {
                hideLoading();
                if (data.success) {
                    const info = data.data;
                    renderRecommendations(
                        `Top Movies in "${info.query_genre}"`,
                        `Popularity ranking for users new to the system, calculated using Bayesian weighted averages of ratings.`,
                        info.recommendations,
                        'score'
                    );
                } else {
                    renderError(data.error);
                }
            })
            .catch(err => {
                hideLoading();
                renderError("Network error or server unavailable.");
            });
    });
});

// Helper polyfill for older browsers
if (!String.prototype.strip) {
    String.prototype.strip = function() {
        return this.trim();
    };
}
