import os
import subprocess

# Define the target string to search for inside the files
TARGET_STRING1 = "Response preview: COVERAGE: org."
#"KeyboardInterrupt"
#"Ministral"
TARGET_STRING2 ="You exceeded your current quota" 

TARGET_STRING3 = "Rate limit reached for gpt-4o-mini"
#"unmutated"
TARGET_STRING4 = "No method body found"
#"Interrupted by user (Ctrl+C)"

# Set the path to your directory ('.' means the current working directory)
for i in range(0,1):
    if i == 0:
        #continue
        DIRECTORY_PATH = "Lang_results_overload_fix"
    elif i == 1:
        DIRECTORY_PATH = "Chart_results_overload_fix"
    elif i == 2:
        DIRECTORY_PATH = "Csv_results_overload_fix"
    elif i == 3:
        DIRECTORY_PATH = "Cli_results_overload_fix"
    elif i == 4:
        continue
        #DIRECTORY_PATH = "Math_results_new"

    def clean_interrupted_files(directory):
        deleted_count = 0
        total = 0
        # Loop through all files in the specified directory
        for filename in os.listdir(directory):
            total += 1
            # Only process files ending with .txt
            if filename.endswith(".txt"):
                file_path = os.path.join(directory, filename)
                #print(f"Checking file: {filename}")
                try:
                    # Open and read the file with UTF-8 encoding to support emojis/symbols
                    with open(file_path, "r", encoding="utf-8") as file:
                        content = file.read()

                    # Check if the exact interruption message is inside the file
                    if TARGET_STRING4 not in content: 
                        #or TARGET_STRING2 in content or TARGET_STRING3 in content :
                        #os.remove(file_path)
                        #print(f"Deleted: {filename}")
                        deleted_count += 1

                except Exception as e:
                    print(f"Could not process file {filename}: {e}")

        print(f"\nTotal: {total}. {DIRECTORY_PATH}: {deleted_count}")

    if __name__ == "__main__":
        clean_interrupted_files(DIRECTORY_PATH)
