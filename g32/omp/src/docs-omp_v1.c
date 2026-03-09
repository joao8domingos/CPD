#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>
#include <float.h>
#define MAX_LINE 65536


int c, d, s;
double **matrix;

void read_file(char *file) {
    FILE *f = fopen(file, "r");

    if (f == NULL) {
        printf("Error opening file\n");
        exit(1);
    }

    char line[MAX_LINE];
    int count = 0;

    while (fgets(line, MAX_LINE, f) != NULL) {

        if (count == 0) {
            char *cab = strtok(line, " ");
            char *doc = strtok(NULL, " ");
            char *sub = strtok(NULL, " ");

            c = atoi(cab);
            d = atoi(doc);
            s = atoi(sub);

            // Coalescent memory allocation
            matrix = malloc(d * sizeof(double *));

            matrix[0] = malloc(d * s * sizeof(double));

            for (int i = 1; i < d; i++)
            {
                matrix[i] = matrix[0] + i * s;
            }
        }
        else {
            char *id = strtok(line, " ");
            int id_int = atoi(id);

            for (int i = 0; i < s; i++) {
                char *score_s = strtok(NULL, " "); 
                double score = atof(score_s);

                matrix[id_int][i] = score;
            }

        }

        count++;
    }

    fclose(f);

    
}

void new_cab_doc(double cabinet_sub[c][s], int cabinet_doc[d], int *changed) {
    int local_changed = 0;

    #pragma omp for schedule(guided) nowait  //schedule(static)
    for (int i = 0; i < d; i++) {
        double min_dist = DBL_MAX;
        int best_cab = -1;

        for (int j = 0; j < c; j++) {
            double dist = 0.0;

            //#pragma omp simd reduction(+:dist)
            for (int k = 0; k < s; k++) {
                double diff = matrix[i][k] - cabinet_sub[j][k];
                dist += diff * diff;
                
                /*
                if (dist > min_dist) {
                    break;
                }
                */ 
                
                
            }

            if (dist < min_dist) {
                min_dist = dist;
                best_cab = j;
            }
        }

        if (best_cab != cabinet_doc[i]) {
            cabinet_doc[i] = best_cab;
            local_changed = 1;
        }
    }

    //printf("thread %d local_changed=%d\n", omp_get_thread_num(), local_changed);

    #pragma omp atomic update
    *changed |= local_changed;

    //return local_changed;
}

void update_centroids(double cabinet_sub[c][s], int cabinet_doc[d], int count_cab[c]) {
    /*
    #pragma omp single 
    {
    memset(count_cab, 0, c * sizeof(int));
    memset(cabinet_sub, 0, c * s * sizeof(double));

    }
    */

    #pragma omp sections
    {
        #pragma omp section
        memset(count_cab, 0, c * sizeof(int));

        #pragma omp section
        memset(cabinet_sub, 0, c * s * sizeof(double));
    }
    


    // sum scores
    #pragma omp for reduction(+:count_cab[:c])
    for (int i = 0; i < d; i++) {

        //#pragma omp atomic
        count_cab[cabinet_doc[i]]++;

        for (int j = 0; j < s; j++) {
            #pragma omp atomic
            cabinet_sub[cabinet_doc[i]][j] += matrix[i][j];
        }
    }

    //printf("thread %d calling update_centroids 4\n", omp_get_thread_num());
    //fflush(stdout);

    // divide by count
    #pragma omp for schedule(static)
    for (int i = 0; i < c; i++) {

        if (count_cab[i] == 0) {
            continue;
        }

        double inv = 1.0 / count_cab[i];

        //#pragma omp simd
        for (int j = 0; j < s; j++) {
            cabinet_sub[i][j] *= inv;
        }
    }

    //printf("thread %d calling update_centroids 5\n", omp_get_thread_num());
    //fflush(stdout);
}







int main(int argc, char *argv[]) {

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input_file>\n", argv[0]);
        exit(1);
    }

    char *file = argv[1];
    double exec_time = 0.0;

    read_file(file);

    //int cabinet_doc[d];

    exec_time = -omp_get_wtime();

    //double cabinet_sub[c][s];
    //int count_cab[c];

    int *cabinet_doc = malloc(d * sizeof(int));
    int *count_cab = calloc(c, sizeof(int));
    double (*cabinet_sub)[s] = calloc(c * s, sizeof(double));

    int changed = 1;

    //#pragma omp parallel for schedule(static)
    #pragma omp parallel
    {
        #pragma omp for
        for (int i = 0; i < d; i++) 
            cabinet_doc[i] = i % c;
        
        //printf("thread %d calling update_centroids\n", omp_get_thread_num());
        //fflush(stdout);

        update_centroids(cabinet_sub, cabinet_doc, count_cab);
        
        while (changed) {
            //printf("thread %d before changed = %d\n", omp_get_thread_num(), changed);
            //fflush(stdout);

            #pragma omp barrier

            #pragma omp single
            {
            changed = 0;
            //printf("entrei changed = %d\n", changed);
            }

            //printf("thread %d calling new_cab_doc\n", omp_get_thread_num());
            new_cab_doc(cabinet_sub, cabinet_doc, &changed);

            #pragma omp barrier

            //printf("thread %d after new_cab_doc changed = %d\n", omp_get_thread_num(), changed);

            if (changed) {
                update_centroids(cabinet_sub, cabinet_doc, count_cab);
            }
        }

    }

    exec_time += omp_get_wtime();
    fprintf(stderr, "%.1fs\n", exec_time);

    //free(cabinet_doc);
    //free(cabinet_sub);
    //free(count_cab);

    FILE *fout = fopen("output.txt", "w");

    for (int i = 0; i < d; i++) {
        printf("%d\n", cabinet_doc[i]);
        fprintf(fout, "%d\n", cabinet_doc[i]);
        
    }

    fclose(fout);

    return 0;
}
