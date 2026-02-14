import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from kmeans_alg import KMeans
import time
import os

def run_experiments():
    #create image paths so that the experiment recognizes the images we are loading to the folder
    image_paths = ['hestain.bmp', 'football.bmp', 'camilo_polo.jpeg']
    
    #set the values of k (amount of clusters) we want to run the experiment with at each iteration)
    k_values = [2, 3, 4, 5, 6]
    

    n_restarts = 3

    # process each image and run the Kmeans algorithm for each valule of k (we have 2 provided images and 1 custom image that we will run the experiment on)
    for image_path in image_paths:
        # make sure that the image path rerpesented by "image_path" exists to avoid the function crashing
        if not os.path.exists(image_path):
            # we print a message to clarify that it doesn't exist if it doesn't and we skip to the next image in the list
            print(f"Image {image_path} not found. Skipping...")
            continue

        # clarifies which image we are running the experiment on at the moment    
        print(f"\n--- Processing {image_path} ---")
        
        # imported Image from PIL library to open the image 
        # ensure that the image is converted to RGB so that it can remain consistent with how the Kmeans algorithm works
        img = Image.open(image_path).convert('RGB')

        # img now holds information about the image we are working with, which we now want to turn into an array
        # this array looks like a 3D array where the dimensions are the height of the image, it's width, and a z-axis with size 3 holding RGB information for each pixel
        img_array = np.array(img)
        #we assign each dimension's range to variables h, w, and d in order to reconstruct the image after we run the kmeans algorithm
        h, w, d = img_array.shape
        
        # the kmeans algorithm doesn't use the structure of "img_array" it takes in all pixels lined up in the same dimension
        #we reshape our array to flatten the height and the width of the image and line up all of the pixels to be ran through the Kmeans algorithm
        pixels = img_array.reshape(-1, 3)
        
        # this is the part where we initiate the iterations of the k means algorithm for each value of k in our list to see which one is best to categorize our data
        for k in k_values:
            # clarifying which value of k we are running the experiment for
            print(f"  Running for k={k}...", end=" ")
            
            # these are values that we set up to repeat the experiment with each image and each value of k, and retain the best result
            # we do this to avoid getting stuck in a bad local minimum and get a consistent and comparable result between each the experiments for each k
            # setting the default for best_wcss to infinity so that any result will be the best one yet
            best_wcss = float('inf')
            # just a placeholder for the best model yet
            best_model = None
            # placeholder
            best_time = 0
            # placeholder
            best_iters = 0
            
            # establishes the time at which the experiment started (this is a value representing the time passed after "Epoch")
            start_time = time.time()
            
            # here we attempt an experiment (working under a specific iteration of k and a specific image) n_restarts (in this case 3) to see which of the three gives us the best result
            for attempt in range(n_restarts):
                # initiating an instance of the KMeans class with the current value of k
                kmeans = KMeans(k=k) 
                # we declare variables to hold the return values of the fit function we defined under ourr KMeans class
                labels, centroids, wcss, iters = kmeans.fit(pixels)
                
                # given we kept the wcss values in our Kmeans algorithm, we can check if the current wcss calue is better than the previous best
                # if it is, we update the best wcss calue, assign the current labels and centroids as the best model and update best_iters to hold the best number of iterations so far
                if wcss < best_wcss:
                    best_wcss = wcss
                    best_model = (labels, centroids)
                    best_iters = iters
            
            # declare the end time of the experiment
            end_time = time.time()
            # we calculate the amount of time the algorith took to run
            total_runtime = end_time - start_time
            
            # print the results for this calue of k
            print(f"Done. (Best Iters: {best_iters}, Total Runtime: {total_runtime:.2f}s)")
            
            # this section is where we compress the image using the best model for our current k 
            # extract the labels and centroid RGB values from the best model
            labels, centroids = best_model
            # using fancy indexing from NumPy, create a new array where all pixels have the RGB values of their assigned centroid, which results in the compressed images we want for each value of k
            compressed_pixels = centroids[labels] 

            # reshape the compressed 2 d array back to the original 3d structore of the image info
            # bring it back from the floats we did the calculations with to the uint8 format that images can be structured on and undestand
            compressed_img_array = compressed_pixels.reshape(h, w, d).astype('uint8')
            
            # save the comrpessed image specifying how many clusters were used in it's compression
            output_filename = f"compressed_{image_path.split('.')[0]}_k{k}.png"
            # takes our matrix of numbers and imsave turns it into an image that is saved in our folder
            plt.imsave(output_filename, compressed_img_array)

if __name__ == "__main__":
    run_experiments()