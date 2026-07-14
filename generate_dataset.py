import os
import pandas as pd
import numpy as np
import random

def create_dataset():
    print("Generating Movie Recommendation Dataset...")
    os.makedirs('dataset', exist_ok=True)
    
    # 1. Define 50 iconic movies with rich descriptions and keywords for Content-Based Filtering
    movies_data = [
        # Sci-Fi / Action
        {
            "movieId": 1,
            "title": "Avatar",
            "genres": "Action|Adventure|Fantasy|Sci-Fi",
            "description": "A paraplegic Marine dispatched to the moon Pandora on a unique mission becomes torn between following his orders and protecting the world he feels is his home.",
            "keywords": "alien pandora space marine soldier tribe future planet blue avatar"
        },
        {
            "movieId": 2,
            "title": "Guardians of the Galaxy",
            "genres": "Action|Adventure|Sci-Fi",
            "description": "A group of intergalactic criminals must pull together to stop a fanatical warrior with plans to purge the universe.",
            "keywords": "space galaxy marvel superhero alien raccoon team adventure comic star-lord"
        },
        {
            "movieId": 3,
            "title": "The Avengers",
            "genres": "Action|Adventure|Sci-Fi",
            "description": "Earth's mightiest heroes must come together and learn to fight as a team if they are to stop the mischievous Loki and his alien army from enslaving Humanity.",
            "keywords": "superhero marvel ironman captainamerica thor hulk alien invasion team shield"
        },
        {
            "movieId": 4,
            "title": "Interstellar",
            "genres": "Adventure|Drama|Sci-Fi",
            "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
            "keywords": "space wormhole blackhole time-travel astronaut father-daughter future physics cooper tesseract"
        },
        {
            "movieId": 5,
            "title": "Star Wars: Episode IV - A New Hope",
            "genres": "Action|Adventure|Sci-Fi",
            "description": "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, a Wookiee and two droids to save the galaxy from the Empire's world-destroying battle station.",
            "keywords": "space empire jedi force galaxy alien rebellion princess lightsaber luke darth-vader"
        },
        {
            "movieId": 6,
            "title": "Star Trek",
            "genres": "Action|Adventure|Sci-Fi",
            "description": "The brash James T. Kirk tries to live up to his father's legacy with Mr. Spock keeping him in check as a vengeful Romulan from the future creates black holes to destroy the Federation.",
            "keywords": "space starfleet spaceship alien time-travel future federation enterprise vulcan"
        },
        {
            "movieId": 7,
            "title": "The Matrix",
            "genres": "Action|Sci-Fi",
            "description": "When a beautiful stranger leads computer hacker Neo to a forbidding underworld, he discovers the shocking truth--the life he knows is the elaborate deception of an evil cyber-intelligence.",
            "keywords": "cyberpunk virtual-reality rebellion machine artificial-intelligence bullet-time hacker redpill morpheus neo"
        },
        {
            "movieId": 8,
            "title": "Inception",
            "genres": "Action|Sci-Fi|Thriller",
            "description": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
            "keywords": "dream subconscious mind-bending thief heist manipulation sleep labyrinth totem"
        },
        {
            "movieId": 9,
            "title": "The Terminator",
            "genres": "Action|Sci-Fi",
            "description": "A cyborg assassin is sent back in time from 2029 to 1984 to kill Sarah Connor, whose unborn son will one day save mankind from extinction.",
            "keywords": "cyborg robot assassin time-travel future rebel resistance target"
        },
        {
            "movieId": 10,
            "title": "Terminator 2: Judgment Day",
            "genres": "Action|Sci-Fi",
            "description": "A cyborg, identical to the one who failed to kill Sarah Connor, must now protect her ten-year-old son John from a more advanced and powerful cyborg.",
            "keywords": "cyborg robot protector liquid-metal action future nuclear-war sequel"
        },
        {
            "movieId": 11,
            "title": "Blade Runner 2049",
            "genres": "Sci-Fi|Thriller",
            "description": "A new blade runner, LAPD Officer K, unearths a long-buried secret that has the potential to plunge what's left of society into chaos.",
            "keywords": "replicant cyberpunk detective future neon dystopia synthetic memory officer-k"
        },
        {
            "movieId": 12,
            "title": "Alien",
            "genres": "Horror|Sci-Fi",
            "description": "The crew of a commercial spacecraft encounter a deadly lifeform after investigating an unknown transmission on an isolated planetoid.",
            "keywords": "spaceship alien horror survival space cargo monster parasite"
        },
        {
            "movieId": 13,
            "title": "Back to the Future",
            "genres": "Adventure|Comedy|Sci-Fi",
            "description": "Marty McFly, a 17-year-old high school student, is accidentally sent thirty years into the past in a time-traveling DeLorean invented by his close friend, the eccentric scientist Doc Brown.",
            "keywords": "time-travel 1950s highschool delorean scientist parent-paradox comedy"
        },
        
        # Drama / Romance
        {
            "movieId": 14,
            "title": "Titanic",
            "genres": "Drama|Romance",
            "description": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic.",
            "keywords": "ship sinking tragedy love-story class-conflict wealth artist ocean disaster rose jack"
        },
        {
            "movieId": 15,
            "title": "The Notebook",
            "genres": "Drama|Romance",
            "description": "A poor and passionate young man falls in love with a rich young woman and gives her a sense of freedom. However, they are soon separated by their social differences.",
            "keywords": "love-story romance letters separation memory class-difference summer-love old-age"
        },
        {
            "movieId": 16,
            "title": "La La Land",
            "genres": "Comedy|Drama|Music|Romance",
            "description": "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations for the future.",
            "keywords": "musical jazz actress pianist love-story hollywood dance dreams audition"
        },
        {
            "movieId": 17,
            "title": "Pride & Prejudice",
            "genres": "Drama|Romance",
            "description": "Sparks fly when spirited Elizabeth Bennet meets single, rich, and proud Mr. Darcy. But Mr. Darcy reluctantly finds himself falling in love with a woman beneath his class.",
            "keywords": "classic literature historical england class-difference marriage family sisters mr-darcy"
        },
        {
            "movieId": 18,
            "title": "A Walk to Remember",
            "genres": "Drama|Romance",
            "description": "The story of two North Carolina teens, Landon Carter and Jamie Sullivan, who are thrown together after Landon gets into trouble and is made to do community service.",
            "keywords": "teen highschool terminal-illness faith love-story list transformation school-play"
        },
        {
            "movieId": 19,
            "title": "The Fault in Our Stars",
            "genres": "Drama|Romance",
            "description": "Two teenage cancer patients meet in a support group and embark on a life-affirming journey to Amsterdam to meet a reclusive author.",
            "keywords": "cancer support-group amsterdam book author young-adult emotional"
        },
        {
            "movieId": 20,
            "title": "Crazy Rich Asians",
            "genres": "Comedy|Romance",
            "description": "This contemporary romantic comedy, based on a global bestseller, follows native New Yorker Rachel Chu to Singapore to meet her boyfriend's family.",
            "keywords": "singapore wealth family-pressure culture-clash wedding luxury mother-in-law"
        },
        {
            "movieId": 21,
            "title": "Before Sunrise",
            "genres": "Drama|Romance",
            "description": "A young man and woman meet on a train in Europe, and wind up spending one evening together in Vienna. However, they both know this will probably be their only night together.",
            "keywords": "vienna conversation connection walking-around spontaneous romance philosophical"
        },
        {
            "movieId": 22,
            "title": "Eternal Sunshine of the Spotless Mind",
            "genres": "Drama|Romance|Sci-Fi",
            "description": "When their relationship turns sour, a couple undergoes a medical procedure to have each other erased from their memories.",
            "keywords": "memory-erasing heartbreak subconscious surreal love relationship non-linear"
        },
        
        # Crime / Thriller
        {
            "movieId": 23,
            "title": "The Dark Knight",
            "genres": "Action|Crime|Drama|Thriller",
            "description": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.",
            "keywords": "batman joker dc-comics superhero vigilante crime gotham city chaos dark-knight"
        },
        {
            "movieId": 24,
            "title": "Pulp Fiction",
            "genres": "Crime|Drama",
            "description": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.",
            "keywords": "hitman mobster boxer drugs robbery crime non-linear tarantino suitcase dialogue"
        },
        {
            "movieId": 25,
            "title": "The Godfather",
            "genres": "Crime|Drama",
            "description": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son.",
            "keywords": "mafia crime family violence patriarch succession vintage new-york corleone"
        },
        {
            "movieId": 26,
            "title": "The Silence of the Lambs",
            "genres": "Crime|Drama|Thriller",
            "description": "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer, a madman who skins his victims.",
            "keywords": "serial-killer cannibal fbi detective profiling psychological horror Hannibal"
        },
        {
            "movieId": 27,
            "title": "Se7en",
            "genres": "Crime|Drama|Mystery|Thriller",
            "description": "Two detectives, a rookie and a veteran, hunt a serial killer who uses the seven deadly sins as his motives.",
            "keywords": "serial-killer detective seven-sins rain dark mystery twist-ending crime"
        },
        {
            "movieId": 28,
            "title": "Fight Club",
            "genres": "Drama",
            "description": "An insomniac office worker and a devil-may-care soap maker form an underground fight club that evolves into much more.",
            "keywords": "insomnia alter-ego anti-consumerism underground-club split-personality Tyler-Durden"
        },
        
        # Animation / Children / Fantasy
        {
            "movieId": 29,
            "title": "The Lion King",
            "genres": "Animation|Adventure|Drama",
            "description": "Lion prince Simba and his father are targeted by his bitter uncle Scar, who wants to ascend the throne himself.",
            "keywords": "lion animal prince savannah uncle musical disney cartoon royalty simba"
        },
        {
            "movieId": 30,
            "title": "Toy Story",
            "genres": "Animation|Adventure|Comedy",
            "description": "A cowboy doll is profoundly threatened and jealous when a new spaceman figure supplants him as top toy in a boy's room.",
            "keywords": "toys friends rivalry cowboy astronaut animation pixar childhood woody buzz"
        },
        {
            "movieId": 31,
            "title": "Finding Nemo",
            "genres": "Animation|Adventure|Comedy",
            "description": "After his son is captured in the Great Barrier Reef and taken to Sydney, a timid clownfish embarks on a journey to bring him home.",
            "keywords": "ocean fish rescue father-son friendship sydney barrier-reef adventure dory"
        },
        {
            "movieId": 32,
            "title": "Spirited Away",
            "genres": "Animation|Adventure|Fantasy",
            "description": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches, and spirits, and where humans are changed into beasts.",
            "keywords": "spirits witch magic fantasy anime studio-ghibli curse parents dragon chihiro"
        },
        {
            "movieId": 33,
            "title": "Spider-Man: Into the Spider-Verse",
            "genres": "Animation|Action|Adventure|Sci-Fi",
            "description": "Teen Miles Morales becomes the Spider-Man of his universe, and must join with five spider-powered individuals from other dimensions to stop a threat for all realities.",
            "keywords": "spider-man multiverse comic-book marvel superhero parallel-universe animation miles"
        },
        {
            "movieId": 34,
            "title": "Inside Out",
            "genres": "Animation|Adventure|Comedy|Drama|Fantasy",
            "description": "After a young girl is uprooted from her Midwest life and moved to San Francisco, her emotions - Joy, Fear, Anger, Disgust and Sadness - conflict on how best to navigate a new city, house and school.",
            "keywords": "emotions mind memories childhood growing-up pixar joy sadness"
        },
        {
            "movieId": 35,
            "title": "Coco",
            "genres": "Animation|Adventure|Comedy|Family|Fantasy|Music",
            "description": "Aspiring musician Miguel, confronted with his family's ancestral ban on music, enters the Land of the Dead to find his great-great-grandfather, a legendary singer.",
            "keywords": "mexico day-of-dead music family ancestors skeleton guitar grandma-coco"
        },
        {
            "movieId": 36,
            "title": "Shrek",
            "genres": "Animation|Adventure|Comedy|Fantasy",
            "description": "A mean-spirited ogre manages to rescue a beautiful princess for a lord, in order to get his swamp back.",
            "keywords": "ogre swamp princess donkey fairy-tale parody humor green-ogre"
        },
        {
            "movieId": 37,
            "title": "Monsters, Inc.",
            "genres": "Animation|Adventure|Comedy|Fantasy",
            "description": "In order to power the city, monsters have to scare children so that they scream. However, the monsters are actually terrified of the children.",
            "keywords": "monsters child scare door closets factory friendship funny sulley mike"
        },
        {
            "movieId": 38,
            "title": "WALL-E",
            "genres": "Animation|Adventure|Family|Sci-Fi",
            "description": "In the distant future, a small waste-collecting robot inadvertently embarks on a space journey that will ultimately decide the fate of mankind.",
            "keywords": "robot space earth-cleanup future love silent-movie ecology spaceship"
        },
        {
            "movieId": 39,
            "title": "Up",
            "genres": "Animation|Adventure|Comedy|Drama",
            "description": "78-year-old Carl Fredricksen travels to Paradise Falls in his house equipped with balloons, inadvertently taking a young stowaway.",
            "keywords": "balloons flying-house widow adventurer wilderness-explorer dog south-america"
        },
        
        # General Adventure / Action / Drama
        {
            "movieId": 40,
            "title": "Forrest Gump",
            "genres": "Comedy|Drama|Romance",
            "description": "The presidencies of Kennedy and Johnson, the Vietnam War, the Watergate scandal and other historical events unfold from the perspective of an Alabama man with an IQ of 75.",
            "keywords": "history running love-story war friendship sweet simple-man shrimp chocolate"
        },
        {
            "movieId": 41,
            "title": "The Shawshank Redemption",
            "genres": "Drama",
            "description": "Over the course of several years, two convicts form a friendship, seeking consolation and, eventually, redemption through basic compassion.",
            "keywords": "prison escape friendship hope injustice redemption warden library andy-dufresne"
        },
        {
            "movieId": 42,
            "title": "Gladiator",
            "genres": "Action|Adventure|Drama",
            "description": "A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery.",
            "keywords": "rome general gladiator revenge colosseum emperor slavery battle"
        },
        {
            "movieId": 43,
            "title": "Jurassic Park",
            "genres": "Action|Adventure|Sci-Fi",
            "description": "A pragmatic paleontologist visiting an almost complete theme park is tasked with protecting a couple of kids after a power failure causes the park's cloned dinosaurs to run loose.",
            "keywords": "dinosaurs theme-park island escape cloning paleontology adventure t-rex"
        },
        {
            "movieId": 44,
            "title": "The Lord of the Rings: The Fellowship of the Ring",
            "genres": "Adventure|Fantasy",
            "description": "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring and save Middle-earth from the Dark Lord Sauron.",
            "keywords": "hobbit elf dwarf wizard middle-earth one-ring fellowship adventure"
        },
        {
            "movieId": 45,
            "title": "The Lord of the Rings: The Return of the King",
            "genres": "Adventure|Fantasy",
            "description": "Gandalf and Aragorn lead the World of Men against Sauron's army to draw his gaze from Frodo and Sam as they approach Mount Doom with the One Ring.",
            "keywords": "hobbit battle king ring mount-doom middle-earth climax epic"
        },
        {
            "movieId": 46,
            "title": "The Hobbit: An Unexpected Journey",
            "genres": "Adventure|Fantasy",
            "description": "A reluctant Hobbit, Bilbo Baggins, sets out to the Lonely Mountain with a spirited group of dwarves to reclaim their mountain home - and a gold treasure - from the dragon Smaug.",
            "keywords": "hobbit dwarves dragon gold lonely-mountain baggins wizard journey"
        },
        {
            "movieId": 47,
            "title": "Pirates of the Caribbean: The Curse of the Black Pearl",
            "genres": "Action|Adventure|Fantasy",
            "description": "Blacksmith Will Turner teams up with eccentric pirate \"Captain\" Jack Sparrow to save his love, the governor's daughter, from Jack's former pirate allies, who are now undead.",
            "keywords": "pirate treasure ship curse undead swordfight treasure jack-sparrow island"
        },
        {
            "movieId": 48,
            "title": "Ratatouille",
            "genres": "Animation|Adventure|Comedy",
            "description": "A rat who can cook makes an unusual alliance with a young kitchen worker at a famous restaurant.",
            "keywords": "rat cooking chef Paris restaurant food gourmet critic gusteau"
        },
        {
            "movieId": 49,
            "title": "Despicable Me",
            "genres": "Animation|Adventure|Comedy",
            "description": "When a criminal mastermind uses a trio of orphan girls as pawns for a grand scheme, he finds their love is profoundly changing him for the better.",
            "keywords": "villain minions moon-heist orphans adoption cute comedy gadget"
        },
        {
            "movieId": 50,
            "title": "Casablanca",
            "genres": "Drama|Romance|War",
            "description": "In December 1941, a cynical American expatriate encounters a former lover in Moroccan city of Casablanca, leading to complications, sacrifice, and tough choices during WWII.",
            "keywords": "morocco cafe world-war-ii airport lovers sacrifice nostalgia classic"
        }
    ]
    
    # Save movies to dataset/movies.csv
    movies_df = pd.DataFrame(movies_data)
    movies_df.to_csv('dataset/movies.csv', index=False)
    print(f"Saved {len(movies_df)} movies to dataset/movies.csv")
    
    # 2. Generate 100 users and their ratings
    # Assign favorite genres to users to create clear collaborative filtering patterns
    np.random.seed(42)
    random.seed(42)
    
    # Movie genre lists for mapping
    genre_groups = {
        'scifi_action': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 23, 33, 38, 39, 43], # Sci-Fi / Action
        'romance_drama': [14, 15, 16, 17, 18, 19, 20, 21, 22, 40, 41, 44, 45, 46, 50],  # Romance / Drama
        'animation_family': [29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 48, 49],     # Animation / Family
        'crime_thriller': [7, 8, 11, 12, 23, 24, 25, 26, 27, 28, 41, 42]             # Crime / Thriller
    }
    
    ratings_list = []
    
    for user_id in range(1, 101):
        # Determine the user's taste profile
        profile = user_id % 5
        
        # Select active genres and liked movies based on profile
        if profile == 1:
            # User likes Sci-Fi / Action
            liked_movies = genre_groups['scifi_action']
            disliked_movies = genre_groups['romance_drama']
        elif profile == 2:
            # User likes Romance / Drama
            liked_movies = genre_groups['romance_drama']
            disliked_movies = genre_groups['scifi_action']
        elif profile == 3:
            # User likes Animation / Family
            liked_movies = genre_groups['animation_family']
            disliked_movies = genre_groups['crime_thriller']
        elif profile == 4:
            # User likes Crime / Thriller
            liked_movies = genre_groups['crime_thriller']
            disliked_movies = genre_groups['animation_family']
        else:
            # Neutral viewer (mix of all)
            liked_movies = list(range(1, 51))
            disliked_movies = []
            
        # Number of ratings for this user: 15 to 30
        num_ratings = random.randint(15, 30)
        
        # Pick movies to rate
        # 70% from liked list, 20% from neutral, 10% from disliked
        movies_to_rate = []
        
        # Sample liked movies
        sample_liked = random.sample(liked_movies, min(len(liked_movies), int(num_ratings * 0.7)))
        movies_to_rate.extend(sample_liked)
        
        # Sample remaining movies from the entire pool
        remaining_pool = [m for m in range(1, 51) if m not in movies_to_rate]
        sample_remaining = random.sample(remaining_pool, min(len(remaining_pool), num_ratings - len(movies_to_rate)))
        movies_to_rate.extend(sample_remaining)
        
        # Generate ratings
        for movie_id in movies_to_rate:
            # Determine rating based on movie type
            if movie_id in liked_movies and profile != 0:
                # Liked movies get high ratings (4 or 5 stars)
                rating = random.choice([4.0, 4.5, 5.0])
            elif movie_id in disliked_movies and profile != 0:
                # Disliked movies get low ratings (1, 1.5, or 2 stars)
                rating = random.choice([1.0, 1.5, 2.0, 2.5])
            else:
                # Neutral movies get moderate ratings (2.5, 3.0, 3.5, 4.0)
                rating = random.choice([2.5, 3.0, 3.5, 4.0])
                
            # Random timestamp (simulated from 2020 to 2026)
            timestamp = 1609459200 + random.randint(0, 170000000) # epoch seconds
            
            ratings_list.append({
                "userId": user_id,
                "movieId": movie_id,
                "rating": rating,
                "timestamp": timestamp
            })
            
    ratings_df = pd.DataFrame(ratings_list)
    
    # Shuffle the ratings table to make it look realistic
    ratings_df = ratings_df.sample(frac=1, random_state=42).reset_index(drop=True)
    ratings_df.to_csv('dataset/ratings.csv', index=False)
    print(f"Generated {len(ratings_df)} ratings for {ratings_df['userId'].nunique()} users across {ratings_df['movieId'].nunique()} movies.")
    print("Dataset generation complete!")

if __name__ == "__main__":
    create_dataset()
