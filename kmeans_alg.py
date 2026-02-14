import numpy as np

# create a class to represent the KMeans algorithm which we will call in our main.py file to iterate this algorithm until it finds the ideal clusters 
class KMeans:
    def __init__(self, k, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None
        self.wcss = 0 
# arguments:
# k will be defined by the array of k's in main.py which it will iterate over to find the best number of clusters
# add max_iters=100 so that the algorithm doesn't run forever and we can optimize if needed
# uses the argument tol to tell the algorithm that when the cluster moves a distance less than the set tol=1e-4, it can consider itself at the local minimum

    def fit(self, pixels):
        
        # the KMeans algorithm needs to take in the array which holds values for each pixel
        # we take it in as an argument and set m, n to take the range of it's dimensions, which is the number of pixels m and the number of features (RGB: n = 3)
        m, n = pixels.shape
        
        # this is the random initialization step
        # here specifically we pick k random pixels from the image to be the initial centroids
        # m is the range in which we pick the random pixels (total amoing of pixels in the image we passed in) and self.k is the amouint of random pixels that we randomly choose, and replace=False makes each initial centroid unique
        random_indices = np.random.choice(m, self.k, replace=False)

        # apply the indices of those randomly picked pixels to access the RGB data for those specific pixels and make them the initial centroids
        # we turn them into floats so that we can perform the calculations we need in the following lines
        self.centroids = pixels[random_indices].astype(float)

        # set the range of the iterations to be max_iters and start a loop to perform the actual kmeans algorithm 
        # we still keep track of i to now how many iterations it took to converge to the local minimum
        for i in range(self.max_iters):
            # this is the core mathematical step. Euclidean distance is calculated between each pixel RGB information and each centroid RGB information
            # pixels[:, np.newaxis] gives another dimension to the pixels
            # we do this because centroids have dimension (k, 3) and pixels have dimension (m, 3). 
            # in order to do the substraction, we need to extend the pixel array k times to match and calculate all distances with each k centroids
            # we also need to extend the centroids array to match the shape of the pixels array and perform that same distance calculation
            # we specify that we want to sum axis 2, which is the one that holds RGB information 
            distances = np.sum((pixels[:, np.newaxis] - self.centroids) ** 2, axis=2)

            # argmin retirns the indices of the column that represents the cluster with the minimum distance to each pixel
            # this then represents the cluster assignment for each pixel, which is the label of the closest centroid
            # it is an array with the same range of the total number of pixels
            self.labels = np.argmin(distances, axis=1)
            
            # min(distances) gets the actual value of the distances from each pixel to the nearest cluster
            min_distances = np.min(distances, axis=1)
            # sums the distances for every pixel to thir own assigned cluster
            # we want to minimize this so that each pixel is as close as possible to its assigned cluster
            current_wcss = np.sum(min_distances)

            # default matrix with shape (k, 3)
            new_centroids = np.zeros((self.k, n))
            # iteration over every centroid depending on the amount of clusters we are working on
            for j in range(self.k):
                # self.labels == j allowes us to filter our pixels matrix on only those pixels that are assigned to sluster k
                cluster_pixels = pixels[self.labels == j]
                
                # this if statement assignes a new random pixel as the centroid if there are no pixels assigned to that cluster
                if len(cluster_pixels) == 0:
                    new_centroids[j] = pixels[np.random.choice(m)]
                # else, we calculate the mean of all pixels assigned to that cluster and make that the new centroid
                else:
                    new_centroids[j] = np.mean(cluster_pixels, axis=0)

            # linear algebra calculation that finds the total distance which the centroid moved when updated 
            shift = np.linalg.norm(new_centroids - self.centroids)
            # if this distance shift is less than the tolerance value that we set, we can consider the experiment done, and we have found the local minimum that we want
            if shift < self.tol:
                # we make the instance of this KMeans class hold the best centroid
                self.centroids = new_centroids
                # we also make it hold the best within cluster sum of squares
                self.wcss = current_wcss

                # algorithm returns the lables for each pixel, centroid values, wcss, and the number of iterations it took for the algorithm to find the local minimums
                return self.labels, self.centroids, self.wcss, i + 1
            
            # for all of the iterations previous to the algorithm converging, we update self.centroids to be the new ones and self.wcss to be the new within clusetr sum of squares
            self.centroids = new_centroids
            self.wcss = current_wcss
            
        #this part of the algorithm is reached if we get to the maximum number fo iterations without converging, so it will just return the current  values
        return self.labels, self.centroids, self.wcss, self.max_iters