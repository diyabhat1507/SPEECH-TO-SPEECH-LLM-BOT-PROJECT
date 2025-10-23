import speech_recognition as sr
import openai
from gtts import gTTS
import os
import tempfile
import playsound
from transformers.pipelines import pipeline
import threading
import pygame
import time
import pyaudio
import wave

# Initialize speech recognizer with better settings
recognizer = sr.Recognizer()
recognizer.energy_threshold = 4000  # Increase sensitivity
recognizer.dynamic_energy_threshold = True
recognizer.pause_threshold = 0.8  # Shorter pause threshold

# Check available microphones with detailed info
def check_microphones():
    print("=== Available Microphones ===")
    try:
        p = pyaudio.PyAudio()
        for i in range(p.get_device_count()):
            device_info = p.get_device_info_by_index(i)
            if int(device_info['maxInputChannels']) > 0:  # Input device
                print(f"  {i}: {device_info['name']}")
                print(f"     - Sample Rate: {device_info['defaultSampleRate']}")
                print(f"     - Channels: {device_info['maxInputChannels']}")
                print(f"     - Default: {'✓' if device_info['index'] == p.get_default_input_device_info()['index'] else '✗'}")
        p.terminate()
    except Exception as e:
        print(f"Error checking microphones: {e}")
    
    print("\n=== Speech Recognition Microphones ===")
    for index, name in enumerate(sr.Microphone.list_microphone_names()):
        print(f"  {index}: {name}")
    print()

# Test microphone with detailed feedback
def test_microphone():
    print("=== Microphone Test ===")
    try:
        # Test with PyAudio first
        p = pyaudio.PyAudio()
        default_device = p.get_default_input_device_info()
        print(f"Default input device: {default_device['name']}")
        p.terminate()
        
        with sr.Microphone() as source:
            print("Adjusting for ambient noise... Please stay quiet.")
            recognizer.adjust_for_ambient_noise(source, duration=2)
            print(f"Energy threshold set to: {recognizer.energy_threshold}")
            
            print("\nPlease say something to test the microphone...")
            print("(Speak clearly and at normal volume)")
            
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            print("✓ Audio captured successfully!")
            
            # Try multiple recognition services
            print("Testing speech recognition...")
            
            # Try Google Speech Recognition first
            try:
                text = recognizer.recognize_google(audio)
                print(f"✓ Google Speech Recognition: '{text}'")
                return True
            except sr.UnknownValueError:
                print("✗ Google Speech Recognition: Could not understand audio")
            except sr.RequestError as e:
                print(f"✗ Google Speech Recognition error: {e}")
            
            # Try Sphinx (offline) as fallback
            try:
                text = recognizer.recognize_sphinx(audio)
                print(f"✓ Sphinx (offline): '{text}'")
                return True
            except sr.UnknownValueError:
                print("✗ Sphinx: Could not understand audio")
            except Exception as e:
                print(f"✗ Sphinx error: {e}")
            
            print("\n⚠️  Speech recognition failed. Possible issues:")
            print("   - Microphone volume too low")
            print("   - Background noise too high")
            print("   - Speech not clear enough")
            print("   - Internet connection issues (for Google Speech)")
            return False
            
    except Exception as e:
        print(f"✗ Microphone error: {e}")
        return False

# Enhanced microphone selection
def select_microphone():
    print("=== Microphone Selection ===")
    try:
        p = pyaudio.PyAudio()
        input_devices = []
        
        for i in range(p.get_device_count()):
            device_info = p.get_device_info_by_index(i)
            if int(device_info['maxInputChannels']) > 0:
                input_devices.append((i, device_info))
        
        if len(input_devices) == 1:
            print(f"Using only available microphone: {input_devices[0][1]['name']}")
            p.terminate()
            return None  # Use default
        
        print("Available input devices:")
        for i, (idx, device) in enumerate(input_devices):
            default_mark = " (default)" if idx == p.get_default_input_device_info()['index'] else ""
            print(f"  {i+1}: {device['name']}{default_mark}")
        
        p.terminate()
        
        while True:
            try:
                choice = input("\nSelect microphone (1-{}), or press Enter for default: ".format(len(input_devices)))
                if choice.strip() == "":
                    return None
                
                choice_idx = int(choice) - 1
                if 0 <= choice_idx < len(input_devices):
                    selected_device = input_devices[choice_idx]
                    print(f"Selected: {selected_device[1]['name']}")
                    return selected_device[0]
                else:
                    print("Invalid selection. Please try again.")
            except ValueError:
                print("Please enter a valid number.")
            except KeyboardInterrupt:
                return None
                
    except Exception as e:
        print(f"Error selecting microphone: {e}")
        return None

# Initialize local conversational LLM (HuggingFace Transformers pipeline)
try:
    llm = pipeline('text-generation', model='./dialoGPT-small')
    print("✓ Local LLM loaded successfully")
except Exception as e:
    print(f"⚠️  Local LLM loading failed: {e}")
    print("Will use rule-based responses only")
    llm = None

# Global variables
playback_interrupted = False
stop_command_detected = False

# List of interruption keywords
INTERRUPTION_KEYWORDS = ["stop", "cancel", "next", "skip", "shut up", "quiet"]

def interruption_listener():
    global playback_interrupted
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 3000  # Lower threshold for interruption detection
    
    with sr.Microphone() as source:
        while not playback_interrupted:
            try:
                audio = recognizer.listen(source, timeout=0.5, phrase_time_limit=2)
                try:
                    text = recognizer.recognize_google(audio)
                    if any(word in text.lower() for word in INTERRUPTION_KEYWORDS):
                        playback_interrupted = True
                        print("[Interruption detected: stopping playback]")
                        break
                except:
                    continue
            except sr.WaitTimeoutError:
                continue
            except Exception:
                continue

def listen_to_microphone():
    global stop_command_detected
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=10)
            print("✓ Audio captured, processing...")
            
            # Try Google Speech Recognition first
            try:
                text = recognizer.recognize_google(audio)
                print(f"You said: {text}")
                if any(word in text.lower() for word in INTERRUPTION_KEYWORDS):
                    stop_command_detected = True
                else:
                    stop_command_detected = False
                return text
            except sr.UnknownValueError:
                print("✗ Google Speech Recognition: Could not understand audio")
            except sr.RequestError as e:
                print(f"✗ Google Speech Recognition error: {e}")
            
            # Try Sphinx (offline) as fallback
            try:
                text = recognizer.recognize_sphinx(audio)
                print(f"You said (offline): {text}")
                if any(word in text.lower() for word in INTERRUPTION_KEYWORDS):
                    stop_command_detected = True
                else:
                    stop_command_detected = False
                return text
            except sr.UnknownValueError:
                print("✗ Offline recognition: Could not understand audio")
            except Exception as e:
                print(f"✗ Offline recognition error: {e}")
            
            print("⚠️  Could not recognize speech. Please try again.")
            return None
            
        except sr.WaitTimeoutError:
            print("⏰ No speech detected within timeout period.")
            return None
        except Exception as e:
            print(f"❌ Error listening to microphone: {e}")
            return None

def generate_response(prompt):
    # Rule-based responses for common phrases, general knowledge, and fun/classy content
    rules = {
        "hello": "Hi there!",
        "hi": "Hello!",
        "how are you": "I'm just a bot, but I'm doing well!",
        "what is your name": "I'm your AI assistant.",
        "who are you": "I'm your AI assistant.",
        "bye": "Goodbye!",
        "thank you": "You're welcome!",
        "good morning": "Good morning! How can I help you today?",
        "good night": "Good night! Sleep well.",
        "what's up": "Not much, just here to help you!",
        "how's the weather": "I can't check the weather, but I hope it's nice where you are!",
        "tell me a joke": "Why did the computer go to the doctor? Because it had a virus!",
        "tell me a fun fact": "Did you know? Honey never spoils. Archaeologists have found edible honey in ancient Egyptian tombs!",
        "tell me a quote": "'The only way to do great work is to love what you do.' - Steve Jobs",
        "inspire me": "Believe you can and you're halfway there. - Theodore Roosevelt",
        "motivate me": "Success is not final, failure is not fatal: It is the courage to continue that counts. - Winston Churchill",
        "who made you": "I was created by my user with the help of AI!",
        "what can you do": "I can chat, answer questions, tell jokes, share facts, and help you learn!",
        # General Knowledge
        "who is the president of the united states": "As of 2024, the President of the United States is Joe Biden.",
        "what is the tallest mountain": "Mount Everest is the tallest mountain in the world.",
        "what is the largest ocean": "The Pacific Ocean is the largest ocean on Earth.",
        "who invented the telephone": "Alexander Graham Bell is credited with inventing the telephone.",
        # Programming
        "what is a variable": "A variable is a storage location identified by a name that holds data in programming.",
        "what is a function": "A function is a block of code that performs a specific task and can be reused.",
        "what is an array": "An array is a data structure that can hold multiple values of the same type.",
        "what is a loop": "A loop is a programming construct that repeats a block of code multiple times.",
        "what is recursion": "Recursion is a programming technique where a function calls itself.",
        # Maths
        "what is pythagoras theorem": "Pythagoras' theorem states that in a right-angled triangle, the square of the hypotenuse equals the sum of the squares of the other two sides.",
        "what is calculus": "Calculus is a branch of mathematics that studies continuous change, including derivatives and integrals.",
        "what is a prime number": "A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself.",
        "what is pi": "Pi is a mathematical constant approximately equal to 3.14159, representing the ratio of a circle's circumference to its diameter.",
        # Chemistry
        "what is an atom": "An atom is the basic unit of a chemical element.",
        "what is a molecule": "A molecule is a group of atoms bonded together.",
        "what is h2o": "H2O is the chemical formula for water.",
        "what is sodium chloride": "Sodium chloride is common table salt, with the formula NaCl.",
        "what is photosynthesis": "Photosynthesis is the process by which green plants use sunlight to make food from carbon dioxide and water.",
        # Social Media
        "what is facebook": "Facebook is a social media platform for connecting with friends and sharing content.",
        "what is instagram": "Instagram is a social media app for sharing photos and videos.",
        "what is twitter": "Twitter is a social media platform for sharing short messages called tweets.",
        "what is whatsapp": "WhatsApp is a messaging app for sending texts, voice messages, and making calls.",
        "what is youtube": "YouTube is a video-sharing platform where users can upload, view, and share videos."
    }
    # Simple dictionary for word meanings, educational terms, and fun/classy facts
    dictionary = {
        # Programming
        "python": "Python is a popular programming language known for its simplicity and versatility.",
        "java": "Java is a widely-used programming language known for its portability across platforms.",
        "html": "HTML stands for HyperText Markup Language, used to create web pages.",
        "css": "CSS stands for Cascading Style Sheets, used to style web pages.",
        "algorithm": "An algorithm is a set of instructions designed to perform a specific task.",
        "variable": "A variable is a storage location identified by a name that holds data in programming.",
        "function": "A function is a block of code that performs a specific task and can be reused.",
        "array": "An array is a data structure that can hold multiple values of the same type.",
        "loop": "A loop is a programming construct that repeats a block of code multiple times.",
        "recursion": "Recursion is a programming technique where a function calls itself.",
        # Maths
        "pi": "Pi is approximately 3.14159, the ratio of a circle's circumference to its diameter.",
        "prime number": "A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself.",
        "calculus": "Calculus is a branch of mathematics that studies continuous change.",
        "pythagoras theorem": "Pythagoras' theorem relates the sides of a right-angled triangle.",
        # Chemistry
        "atom": "An atom is the basic unit of a chemical element.",
        "molecule": "A molecule is a group of atoms bonded together.",
        "h2o": "H2O is the chemical formula for water.",
        "sodium chloride": "Sodium chloride is common table salt, with the formula NaCl.",
        "photosynthesis": "Photosynthesis is the process by which green plants use sunlight to make food from carbon dioxide and water.",
        # General Knowledge
        "gravity": "Gravity is the force that attracts two bodies toward each other.",
        "ecosystem": "An ecosystem is a community of living organisms and their environment.",
        "mitochondria": "Mitochondria are the powerhouses of the cell, producing energy.",
        "evaporation": "Evaporation is the process by which a liquid turns into a gas.",
        "osmosis": "Osmosis is the movement of water molecules through a semipermeable membrane from a region of low solute concentration to high concentration.",
        "bacteria": "Bacteria are single-celled microorganisms that can be found in various environments.",
        # Social Media
        "facebook": "Facebook is a social media platform for connecting with friends and sharing content.",
        "instagram": "Instagram is a social media app for sharing photos and videos.",
        "twitter": "Twitter is a social media platform for sharing short messages called tweets.",
        "whatsapp": "WhatsApp is a messaging app for sending texts, voice messages, and making calls.",
        "youtube": "YouTube is a video-sharing platform where users can upload, view, and share videos.",
        # Fun Facts
        "honey": "Honey never spoils. Archaeologists have found edible honey in ancient Egyptian tombs!",
        "octopus": "An octopus has three hearts.",
        "banana": "Bananas are berries, but strawberries are not.",
        "moon": "The moon is moving away from Earth at a rate of about 3.8 cm per year.",
        # Quotes
        "steve jobs": "'The only way to do great work is to love what you do.' - Steve Jobs",
        "einstein": "'Imagination is more important than knowledge.' - Albert Einstein",
        "roosevelt": "'Believe you can and you're halfway there.' - Theodore Roosevelt",
        "churchill": "'Success is not final, failure is not fatal: It is the courage to continue that counts.' - Winston Churchill"
    }
    lower_prompt = prompt.lower()
    for key in rules:
        if key in lower_prompt:
            return rules[key]
    # Check for meaning lookup
    if "meaning of" in lower_prompt:
        for word in dictionary:
            if word in lower_prompt:
                return f"The meaning of '{word}' is: {dictionary[word]}"
        return "Sorry, I don't know the meaning of that word."
    # Otherwise, use the LLM if available
    if llm is not None:
        try:
            chat_prompt = f"You: {prompt}\nBot:"
            result = llm(chat_prompt, max_length=30, num_return_sequences=1)
            response = result[0]['generated_text']
            if "Bot:" in response:
                response = response.split("Bot:")[-1].strip()
            response = response.split('\n')[0]
            print(f"Bot: {response}")
            return response
        except Exception as e:
            print(f"LLM error: {e}")
    
    # Fallback response if LLM fails or is not available
    return "I'm sorry, I couldn't generate a response. Please try asking something else."

def speak_text(text):
    global playback_interrupted
    playback_interrupted = False
    tts = gTTS(text=text, lang='en')
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
        temp_path = fp.name
    tts.save(temp_path)
    pygame.mixer.init()
    pygame.mixer.music.load(temp_path)
    pygame.mixer.music.play()
    # Start interruption listener in a background thread
    listener_thread = threading.Thread(target=interruption_listener)
    listener_thread.start()
    start_time = time.time()
    while pygame.mixer.music.get_busy():
        if playback_interrupted:
            pygame.mixer.music.stop()
            break
        # Stop playback after 3 seconds
        if time.time() - start_time > 3:
            pygame.mixer.music.stop()
            print("[Auto-stopped after 3 seconds]")
            break
    listener_thread.join()
    pygame.mixer.quit()
    # Ensure file is deleted only after pygame releases it
    import time as _time
    for _ in range(5):
        try:
            os.remove(temp_path)
            break
        except PermissionError:
            _time.sleep(0.2)
    else:
        print(f"[Warning] Could not delete temp file: {temp_path}")

def main():
    global playback_interrupted, stop_command_detected
    print("=== Speech-to-Speech LLM Bot ===")
    print()
    
    # Check microphones
    check_microphones()
    
    # Offer microphone selection
    selected_mic = select_microphone()
    if selected_mic is not None:
        print(f"Using microphone index: {selected_mic}")
        # Note: In a real implementation, you'd need to modify the Microphone class
        # to accept a device index. For now, we'll use the default.
    
    # Test microphone
    if not test_microphone():
        print("\n⚠️  Microphone test failed. Please check:")
        print("   - Microphone is connected and not muted")
        print("   - Microphone permissions are granted")
        print("   - Volume levels are adequate")
        print("   - No other applications are using the microphone")
        
        retry = input("\nWould you like to retry? (y/n): ").lower().strip()
        if retry != 'y':
            return
    
    print("\n✓ Microphone setup complete!")
    print("🎯 Speech-to-Speech LLM Bot (type Ctrl+C to exit)")
    print("🗣️  Say 'stop', 'skip', 'cancel', 'next', 'shut up', or 'quiet' to interrupt the bot.")
    print("💡 Try asking: 'hello', 'tell me a joke', 'what is python', 'inspire me'")
    print()
    
    while True:
        try:
            playback_interrupted = True  # Interrupt any ongoing playback
            stop_command_detected = False
            
            user_input = listen_to_microphone()
            
            if stop_command_detected:
                playback_interrupted = True
                print("🛑 Interruption command detected, stopping...")
                continue
                
            if user_input:
                print(f"🤖 Processing: '{user_input}'")
                response = generate_response(user_input)
                
                if response and response.strip():
                    print(f"🤖 Bot: {response}")
                    t = threading.Thread(target=speak_text, args=(response,))
                    t.start()
                    t.join(timeout=4)  # Wait for up to 4 seconds for the bot to finish speaking
                    playback_interrupted = True  # Ensure playback is stopped before next listen
                else:
                    print("❌ Bot did not generate a response.")
            else:
                print("🔄 No speech detected, listening again...")
                
        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("🔄 Continuing...")
            continue

# You can customize or add more rule-based responses in the 'rules' dictionary inside generate_response()

if __name__ == "__main__":
    main() 